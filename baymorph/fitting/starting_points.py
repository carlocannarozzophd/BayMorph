"""Starting points of the local searches, read from the image and the model.

The points where the climbs to the maxima of the posterior start do not enter
the posterior, so they may be read from the data. For a model that declares its
components (:class:`baymorph.models.ComponentRoles`) three things make them
better than random points of the prior:

- the centre, the sizes, the axis ratios and the position angles follow from the
  moments of the light in windows of many sizes;
- the model is linear in the fluxes and in the residual background, so their
  best values at given shapes are a small least-squares problem, which needs no
  render;
- one render gives one image of every component, so a few renders give all the
  combinations of these images, compared by linear algebra alone.

The same declaration tells how to leave a false maximum, where every small step
fails: two components that hold each other's place exchange it, and the faintest
component, which may be spent on noise, is drawn again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter
from scipy.optimize import lsq_linear

from baymorph.models.definition import ComponentRoles

if TYPE_CHECKING:
    from baymorph.fitting.image_problem import ImageInferenceProblem

FloatArray = NDArray[np.float64]

EDGE = 0.02
"""A starting point stays at least this far from the edges of the unit cube,
where the logit coordinates of a climb are flat."""

EXCHANGE_EDGE = 0.03
"""The same for the coordinates that an exchange of two components changes."""

INNERMOST = 1.0e-6
"""The same for the coordinates that a proposal takes over from a maximum."""

RENDERS_PER_START = 16
"""Renders of the model spent on each starting point."""

NEW_GEOMETRIES = 62
"""Random geometries tried for the faintest component."""

MAX_COMBINATIONS = 150_000
"""Combinations of component images compared; above it, a random sample."""

SHORTLIST = 1500
"""Best combinations among which the starting points are chosen."""

SEPARATION = 0.15
"""Root mean square distance, over the shape coordinates of the unit cube, that
two starting points keep when there are enough points."""

MAX_MEMORY = 128 * 1024**2
"""Bytes that the whitened images of the components may take. With more pixels
fewer images are drawn."""

BLOCK = 16_384
"""Pixels, and combinations, that enter one matrix product."""

WINDOWS = 21
"""Gaussian windows in which the shape of the light is read, from one pixel to
``LARGEST_WINDOW`` of the shorter side of the image."""

LARGEST_WINDOW = 0.4

CENTRE_WINDOW = 3.0
"""Standard deviation in pixels of the window of the centroid."""


@dataclass(frozen=True)
class _Light:
    """What the image says about the light around one centre.

    ``sizes``, ``axis_ratios`` and ``angles`` hold one value per window.
    """

    x: float
    y: float
    half_light_radius: float
    sizes: FloatArray
    axis_ratios: FloatArray
    angles: FloatArray


class ImageStartingPoints:
    """Starting points of the climbs of one image problem.

    Use :meth:`of`, which answers None for a problem that cannot be read.

    Parameters
    ----------
    problem : ImageInferenceProblem
        Problem whose image, priors and model are read. It is not changed.
    components : sequence of ComponentRoles
        Components of its model.
    background : sequence of str
        Parameters of the residual background, in which the model is linear.

    Attributes
    ----------
    renders : int
        Number of times that the model has been rendered so far.
    """

    def __init__(
        self,
        problem: ImageInferenceProblem,
        components: Sequence[ComponentRoles],
        background: Sequence[str] = (),
    ) -> None:
        self.problem = problem
        self.components = tuple(components)
        self.renders = 0

        names = problem.parameter_names
        where = {name: index for index, name in enumerate(names)}
        ndim = problem.ndim

        self._where = where
        self._amplitudes = [where[one.amplitude] for one in self.components]
        self._background = [where[name] for name in background]
        self._linear = [*self._amplitudes, *self._background]
        self._shapes = np.setdiff1d(np.arange(ndim), self._linear)
        self._cyclic = np.zeros(ndim, dtype=bool)
        self._cyclic[list(problem.cyclic_coordinates)] = True

        self._middle = problem.prior_transform(np.full(ndim, 0.5))
        self._increasing = problem.prior_transform(
            np.full(ndim, 0.75)
        ) > problem.prior_transform(np.full(ndim, 0.25))
        ends = np.array(
            [
                problem.prior_transform(np.full(ndim, end))
                for end in (EDGE, 1.0 - EDGE)
            ]
        )
        self._lower, self._upper = np.sort(ends, axis=0)

        # A coordinate that moves one component only is drawn with it; the
        # coordinates of a shared centre take one value for all of them.
        centres = [name for one in self.components for name in one.centre]
        self._own = [
            [
                where[name]
                for name in (*one.parameters[1:], *one.centre)
                if centres.count(name) < 2
            ]
            for one in self.components
        ]
        self._shared = sorted(
            {where[name] for name in centres if centres.count(name) > 1}
        )

        self._read_image()
        self._planes = self._background_planes()

    @classmethod
    def of(
        cls,
        problem: ImageInferenceProblem,
        components: Sequence[ComponentRoles],
    ) -> ImageStartingPoints | None:
        """Return the starting points of a problem, or None.

        None when the model declares no components or the likelihood has no
        whitened residuals; when the components and the background do not
        account for every sampled parameter; and when the model does not render
        the declared components and nothing else.
        """
        if not components or not problem.likelihood.has_whitened_residuals:
            return None

        declared = {
            name
            for one in components
            for name in (*one.parameters, *one.centre)
        }
        names = problem.parameter_names
        background = [name for name in names if name not in declared]
        known = getattr(
            problem.model_factory, "background_parameter_names", ()
        )

        if not declared.issubset(names) or not set(background).issubset(known):
            return None

        middle = problem.prior_transform(np.full(problem.ndim, 0.5))
        rendered = problem.render_components(middle)

        if rendered is None or set(rendered) != {one.name for one in components}:
            return None

        if background and problem.render_background(middle) is None:
            return None

        found = cls(problem, components, background)
        found.renders += 1

        return found

    def propose(
        self,
        rng: np.random.Generator,
        count: int,
    ) -> list[FloatArray]:
        """Return up to ``count`` starting points, the best first.

        ``RENDERS_PER_START`` renders are spent for each. Most of them draw every
        component with a shape of its own: their images are whitened once, with
        the noise that the data imply, and all the combinations of one image per
        component are compared at their best fluxes and background. The best
        combinations far apart are rendered again and scored with the posterior.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of every random number.
        count : int
            Number of points.

        Returns
        -------
        list of ndarray
            Points of the unit cube, at least ``EDGE`` inside it.
        """
        if count < 1:
            return []

        parts = len(self.components)
        pixels = self.problem.likelihood.n_valid_pixels
        most = MAX_MEMORY // (4 * parts * pixels)
        draws = max(
            2, int(min((RENDERS_PER_START - 2) * count, max(most, 4)))
        )
        common = self._draw(rng, scatter=0.0)
        cubes = np.empty((draws, self.problem.ndim))
        columns = np.empty((pixels, draws, parts), dtype=np.float32)

        for index in range(draws):
            cube = self._draw(rng)
            cube[self._shared] = common[self._shared]
            cubes[index] = self._inside(cube)
            images = self._unit_images(
                self.problem.prior_transform(cubes[index])
            )
            columns[:, index] = self._whitened(images, self._first_source)

        taken = self._best_combinations(rng, columns)
        points = np.tile(common, (len(taken), 1))

        for part, own in enumerate(self._own):
            points[:, own] = cubes[np.ix_(taken[:, part], own)]

        solved = [
            self._solve(points[index])
            for index in self._apart(points, 2 * count)
        ]
        solved = [one for one in solved if np.isfinite(one[1])]
        solved.sort(key=lambda one: -one[1])

        if not solved:
            return []

        points = np.array([cube for cube, _ in solved])

        return [points[index] for index in self._apart(points, count)]

    def alternatives(
        self,
        cube: FloatArray,
        rng: np.random.Generator,
    ) -> list[FloatArray]:
        """Return the points from which a climb may leave the maximum ``cube``.

        The best exchange of two components, and the faintest component drawn
        again. A model of one component has neither.
        """
        if len(self.components) < 2:
            return []

        cube = self._strictly_inside(np.asarray(cube, dtype=float))
        points = self.exchanges(cube)

        if len(points) > 1:
            values = [self._log_posterior(point) for point in points]
            points = [points[int(np.argmax(values))]]

        redrawn = self.faintest_redrawn(cube, rng)

        return points if redrawn is None else [*points, redrawn]

    def exchanges(self, cube: FloatArray) -> list[FloatArray]:
        """Return the point with the places of two components exchanged.

        One point for each pair of components with a size. Each of the two takes
        the flux of the other, its half-light radius and, when both have them,
        its axis ratio, position angle and Sérsic index; what only one of them
        has stays. A value that the prior does not reach stops at
        ``EXCHANGE_EDGE`` from its edge. The exchange of the exchanged point
        gives the first point back when nothing stops there. Nothing is
        rendered.
        """
        theta = self.problem.prior_transform(cube)
        points = []

        for first, second in combinations(self.components, 2):
            if not first.lengths or not second.lengths:
                continue

            target = theta.copy()
            changed = []

            for role in ("amplitude", "axis_ratio", "position_angle", "index"):
                pair = getattr(first, role), getattr(second, role)

                if None in pair:
                    continue

                one, two = (self._where[name] for name in pair)
                target[one], target[two] = theta[two], theta[one]
                changed += [one, two]

                if role == "position_angle":
                    for index in (one, two):
                        target[index] = self._nearest_angle(index, target[index])

            one, two = self._where[first.lengths[0]], self._where[second.lengths[0]]
            ratio = second.half_light / first.half_light
            target[one], target[two] = theta[two] * ratio, theta[one] / ratio
            changed += [one, two]

            point = cube.copy()
            point[changed] = np.where(
                self._cyclic,
                self._unit_cube(target),
                np.clip(
                    self._unit_cube(target), EXCHANGE_EDGE, 1.0 - EXCHANGE_EDGE
                ),
            )[changed]
            points.append(self._strictly_inside(point))

        return points

    def faintest_redrawn(
        self,
        cube: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray | None:
        """Return ``cube`` with a new geometry of its faintest component.

        ``NEW_GEOMETRIES`` are drawn from the prior and rendered once each, with
        the fluxes and the background solved again; the point with the highest
        posterior is returned, or None if none is finite.
        """
        theta = self.problem.prior_transform(cube)
        faintest = int(np.argmin(theta[self._amplitudes]))
        own = self._own[faintest]
        images = self._unit_images(theta)
        source = np.tensordot(theta[self._amplitudes], images, axes=1)
        best, highest = None, -np.inf

        for _ in range(NEW_GEOMETRIES):
            point = cube.copy()
            point[own] = rng.uniform(size=self.problem.ndim)[own]
            point, value = self._solve(point, source=source, rounds=2)

            if value > highest:
                best, highest = point, value

        return best

    # Shapes read from the image

    def _read_image(self) -> None:
        """Keep the light of the image and a first guess of the source.

        The level is the median of the tenth of the pixels farthest from the
        middle of the image; the first source, which sets the noise of the first
        comparison, is the light averaged over 3 x 3 pixels, floored at zero.
        """
        likelihood = self.problem.likelihood
        valid = (
            np.ones(likelihood.image_shape, dtype=bool)
            if likelihood.mask is None
            else ~np.asarray(likelihood.mask, dtype=bool)
        )
        rows, columns = np.nonzero(valid)
        values = np.asarray(likelihood.data, dtype=float)[valid]
        distance = np.hypot(
            columns - np.median(columns), rows - np.median(rows)
        )
        level = np.median(values[distance >= np.quantile(distance, 0.9)])

        light = np.zeros(valid.shape)
        light[valid] = values - level
        share = uniform_filter(valid.astype(float), 3)
        smooth = np.where(
            valid, uniform_filter(light, 3) / np.maximum(share, 1.0e-9), 0.0
        )

        self._x = columns.astype(float)
        self._y = rows.astype(float)
        self._light = light[valid]
        self._smooth = np.maximum(smooth[valid], 0.0)
        self._first_source = np.maximum(smooth, 0.0)
        self._readings: dict[tuple[str, str], _Light | None] = {}

    def _reading(self, centre: tuple[str, str]) -> _Light | None:
        """Return the moments of the light about one centre, or None.

        The centroid is found in a Gaussian window that follows it, inside the
        prior of the centre. The second moments in a window of standard
        deviation ``s`` are freed from it, ``C^-1 = M^-1 - 1 / s^2``. None when
        no window holds positive light.
        """
        if centre in self._readings:
            return self._readings[centre]

        indices = [self._where[name] for name in centre]
        position = self._middle[indices]
        lower, upper = self._lower[indices], self._upper[indices]

        for _ in range(8):
            dx, dy = self._x - position[0], self._y - position[1]
            weight = self._light * np.exp(
                -0.5 * (dx**2 + dy**2) / CENTRE_WINDOW**2
            )
            total = weight.sum()

            if total <= 0.0:
                break

            # The window halves the shift of a source as wide as itself.
            shift = 2.0 * np.array([weight @ dx, weight @ dy]) / total
            position = np.clip(
                position + np.clip(shift, -1.0, 1.0), lower, upper
            )

        dx, dy = self._x - position[0], self._y - position[1]
        distance = np.hypot(dx, dy)
        shapes = []
        largest = max(2.0, LARGEST_WINDOW * min(self.problem.image_shape))

        for size in np.geomspace(1.0, largest, WINDOWS):
            weight = self._light * np.exp(-0.5 * (distance / size) ** 2)
            total = weight.sum()

            if total <= 0.0:
                continue

            cross = weight @ (dx * dy)
            moments = np.array(
                [[weight @ dx**2, cross], [cross, weight @ dy**2]]
            )
            values, vectors = np.linalg.eigh(moments / total)

            if values[0] <= 0.0:
                continue

            inverse = np.maximum(1.0 / values - 1.0 / size**2, 1.0e-3 / size**2)
            shapes.append(
                (
                    size,
                    np.sqrt(inverse[1] / inverse[0]),
                    np.arctan2(vectors[1, 1], vectors[0, 1]),
                )
            )

        reading = None

        if shapes and self._smooth.sum() > 0.0:
            order = np.argsort(distance, kind="stable")
            growth = np.cumsum(self._smooth[order])
            half = distance[order][np.searchsorted(growth, 0.5 * growth[-1])]
            sizes, axis_ratios, angles = np.array(shapes).T
            reading = _Light(
                x=float(position[0]),
                y=float(position[1]),
                half_light_radius=max(float(half), 1.0),
                sizes=sizes,
                axis_ratios=axis_ratios,
                angles=angles,
            )

        self._readings[centre] = reading

        return reading

    def _draw(
        self,
        rng: np.random.Generator,
        scatter: float = 0.3,
    ) -> FloatArray:
        """Return a point of the prior with the shapes read from the image.

        Every component takes a size about the half-light radius of the image,
        and the axis ratio and the angle that the light has at that size, so no
        component is told which one it is. What the image does not say, and a
        value that the prior excludes, stay those of the random point.
        ``scatter`` is that of the centre, in pixels.
        """
        cube = rng.uniform(size=self.problem.ndim)
        target = self.problem.prior_transform(cube)
        read = []

        for one in self.components:
            light = self._reading(one.centre)
            shift = scatter * rng.normal(size=2)
            size = 10.0 ** rng.uniform(-0.8, 0.5)
            spread = 0.25 if len(one.lengths) > 1 else 0.1
            factors = 10.0 ** rng.normal(0.0, spread, size=len(one.lengths))
            keeps_shape = rng.uniform() < 0.85
            noise = rng.normal(size=2)

            if light is None:
                continue

            size *= light.half_light_radius
            window = int(np.argmin(np.abs(np.log(light.sizes / size))))
            axis_ratio = min(light.axis_ratios[window], 1.0)
            values = {
                one.centre[0]: light.x + shift[0],
                one.centre[1]: light.y + shift[1],
                **dict(zip(one.lengths, size * factors, strict=True)),
            }

            if keeps_shape and one.axis_ratio is not None:
                values[one.axis_ratio] = np.clip(
                    axis_ratio + 0.12 * noise[0], 0.05, 0.98
                )

            if keeps_shape and one.position_angle is not None:
                # The rounder the light, the less its angle is known.
                values[one.position_angle] = self._nearest_angle(
                    self._where[one.position_angle],
                    light.angles[window]
                    + noise[1] * min(0.2 / (1.02 - axis_ratio), 1.5),
                )

            for name, value in values.items():
                target[self._where[name]] = value
                read.append(self._where[name])

        if read:
            found = self._unit_cube(target)
            inside = self._cyclic | ((found > EDGE) & (found < 1.0 - EDGE))
            read = [index for index in read if inside[index]]
            cube[read] = found[read]

        return self._inside(cube)

    # Images of the components, fluxes and background

    def _unit_images(self, theta: FloatArray) -> FloatArray:
        """Render the image of every component for a unit flux, once."""
        images = self.problem.render_components(theta)
        self.renders += 1

        return np.stack(
            [
                images[one.name] / theta[index]
                for one, index in zip(
                    self.components, self._amplitudes, strict=True
                )
            ]
        )

    def _background_planes(self) -> FloatArray:
        """Return the images that multiply the parameters of the background."""
        planes = np.empty((len(self._background), *self.problem.image_shape))

        for row, index in enumerate(self._background):
            sides = []

            for value in (self._lower[index], self._upper[index]):
                theta = self._middle.copy()
                theta[self._background] = 0.0
                theta[index] = value
                sides.append(self.problem.render_background(theta))

            planes[row] = (sides[1] - sides[0]) / (
                self._upper[index] - self._lower[index]
            )

        return planes

    def _whitened(self, images: FloatArray, source: FloatArray) -> FloatArray:
        """Return the whitened images with the noise of ``source``."""
        return self.problem.likelihood.whitened_images(images, source=source)

    def _whitened_data(self, source: FloatArray) -> FloatArray:
        """Return the whitened data with the noise of ``source``."""
        likelihood = self.problem.likelihood

        return likelihood.whitened_residuals(
            np.zeros(likelihood.image_shape), source=source
        )[0]

    def _best_combinations(
        self,
        rng: np.random.Generator,
        columns: NDArray[np.float32],
    ) -> NDArray[np.int64]:
        """Return the draws of every component in the best combinations.

        ``columns`` holds the whitened images, shape ``(pixels, draws, parts)``.
        A combination takes one draw of each component: its fluxes and its
        background follow from the normal equations and are clipped to their
        priors. The rows returned are the best ``SHORTLIST``, the best first.
        """
        pixels, draws, parts = columns.shape
        columns = columns.reshape(pixels, draws * parts)
        planes = (
            self._whitened(self._planes, self._first_source)
            if len(self._planes)
            else np.empty((pixels, 0))
        )
        data = self._whitened_data(self._first_source)
        width = draws * parts + planes.shape[1]
        gram, right = np.zeros((width, width)), np.zeros(width)

        for start in range(0, pixels, BLOCK):
            rows = slice(start, start + BLOCK)
            block = np.hstack([columns[rows].astype(float), planes[rows]])
            gram += block.T @ block
            right += block.T @ data[rows]

        norm = np.sqrt(np.diag(gram)) + 1.0e-300
        gram /= norm * norm[:, None]
        right /= norm

        if draws**parts <= MAX_COMBINATIONS:
            taken = np.stack(
                np.unravel_index(np.arange(draws**parts), (draws,) * parts),
                axis=1,
            )
        else:
            taken = rng.integers(draws, size=(MAX_COMBINATIONS, parts))

        chosen = np.hstack(
            [
                taken * parts + np.arange(parts),
                np.tile(np.arange(draws * parts, width), (len(taken), 1)),
            ]
        )
        lower, upper = self._lower[self._linear], self._upper[self._linear]
        misfit = np.empty(len(taken))

        for start in range(0, len(taken), BLOCK):
            rows = slice(start, start + BLOCK)
            block = chosen[rows]
            matrix = gram[block[:, :, None], block[:, None, :]]
            matrix = matrix + 1.0e-9 * np.eye(block.shape[1])
            target = right[block]
            values = np.linalg.solve(matrix, target[:, :, None])[:, :, 0]
            values = np.clip(values, lower * norm[block], upper * norm[block])
            misfit[rows] = np.einsum(
                "ni,nij,nj->n", values, matrix, values
            ) - 2.0 * np.einsum("ni,ni->n", values, target)

        return taken[np.argsort(misfit, kind="stable")[:SHORTLIST]]

    def _solve(
        self,
        cube: FloatArray,
        source: FloatArray | None = None,
        rounds: int = 3,
    ) -> tuple[FloatArray, float]:
        """Return a point with the best fluxes and background for its shapes.

        One render. The noise depends on the source, so the least-squares
        problem, bounded by the priors, is solved ``rounds`` times, first with
        the noise of ``source``. The second value is the exact log posterior of
        the point in the coordinates of a climb.
        """
        likelihood = self.problem.likelihood
        cube = self._inside(cube)
        images = self._unit_images(self.problem.prior_transform(cube))
        parts = np.concatenate([images, self._planes])
        lower, upper = self._lower[self._linear], self._upper[self._linear]
        source = self._first_source if source is None else source

        for _ in range(rounds if likelihood.requires_source else 1):
            columns = self._whitened(parts, source)
            norm = np.sqrt(np.sum(columns**2, axis=0)) + 1.0e-300
            factor, triangle = np.linalg.qr(columns / norm)
            values = lsq_linear(
                triangle,
                factor.T @ self._whitened_data(source),
                bounds=(lower * norm, upper * norm),
                method="bvls",
            ).x
            values = np.clip(values / norm, lower, upper)
            source = np.tensordot(values[: len(images)], images, axes=1)

        theta = self._middle.copy()
        theta[self._linear] = values
        cube[self._linear] = self._unit_cube(theta)[self._linear]
        cube = self._inside(cube)
        values = self.problem.prior_transform(cube)[self._linear]
        source = np.tensordot(values[: len(images)], images, axes=1)
        residuals, constant = likelihood.whitened_residuals(
            np.tensordot(values, parts, axes=1), source=source
        )

        return cube, float(
            -0.5 * residuals @ residuals + constant + self._log_prior(cube)
        )

    # Coordinates

    def _unit_cube(self, theta: FloatArray) -> FloatArray:
        """Invert the priors, all of them at once, by bisection.

        A value outside its prior ends at an edge of the unit cube.
        """
        lower, upper = np.zeros(theta.size), np.ones(theta.size)

        for _ in range(54):
            middle = 0.5 * (lower + upper)
            above = (
                self.problem.prior_transform(middle) < theta
            ) == self._increasing
            lower = np.where(above, middle, lower)
            upper = np.where(above, upper, middle)

        return 0.5 * (lower + upper)

    def _nearest_angle(self, index: int, angle: float) -> float:
        """Return the same position angle within a quarter turn of the prior."""
        middle = self._middle[index]

        return angle - np.pi * np.floor((angle - middle) / np.pi + 0.5)

    def _inside(self, cube: FloatArray) -> FloatArray:
        """Return the point at least ``EDGE`` inside the unit cube."""
        return self._strictly_inside(cube, EDGE)

    def _strictly_inside(
        self, cube: FloatArray, edge: float = INNERMOST
    ) -> FloatArray:
        """Return the point ``edge`` inside; a cyclic coordinate goes round."""
        return np.where(
            self._cyclic,
            np.clip(np.mod(cube, 1.0), INNERMOST, 1.0 - INNERMOST),
            np.clip(cube, edge, 1.0 - edge),
        )

    def _log_prior(self, cube: FloatArray) -> float:
        """Return the prior density in logit coordinates, cyclic ones aside."""
        return float(np.sum(np.log(cube * (1.0 - cube))[~self._cyclic]))

    def _log_posterior(self, cube: FloatArray) -> float:
        """Return the log posterior in the coordinates of a climb."""
        self.renders += 1
        value = self.problem.log_likelihood(self.problem.prior_transform(cube))

        return value + self._log_prior(cube) if np.isfinite(value) else -np.inf

    def _apart(self, cubes: FloatArray, count: int) -> list[int]:
        """Return the first points of a sorted list that lie far apart.

        The distance is the root mean square over the shape coordinates, the
        cyclic ones around the circle. It starts from ``SEPARATION`` and shrinks
        until there are ``count`` points.
        """
        shapes = cubes[:, self._shapes]
        cyclic = self._cyclic[self._shapes]
        nearest = np.full(len(cubes), np.inf)
        least = SEPARATION
        kept: list[int] = []

        while len(kept) < count and least > 1.0e-3:
            free = np.flatnonzero(nearest >= least)

            if free.size == 0:
                least *= 0.7
                continue

            kept.append(int(free[0]))
            gap = np.abs(shapes - shapes[free[0]])
            gap = np.where(cyclic, np.minimum(gap, 1.0 - gap), gap)
            nearest = np.minimum(nearest, np.sqrt(np.mean(gap**2, axis=1)))

        return kept
