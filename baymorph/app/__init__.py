"""Browser application of BayMorph (preview, started by ``baymorph app``).

The subpackage serves a local page that drives the same public workflow as the
terminal: open a FITS image, load and edit a configuration in the project's
``configs/`` folder, run ``baymorph run`` as a child process and read the
products it wrote.

- ``server``: the HTTP server, bound to ``127.0.0.1`` only (standard library).
- ``session``: the session state persisted in ``<project>/.baymorph-app/``.
- ``engine``: the only module that calls BayMorph's scientific API.
- ``jobs``: the runner of the fit child process.

Importing this package has no side effects: it imports none of its modules, so
``baymorph.cli`` stays free of the server until ``baymorph app`` runs.
"""
