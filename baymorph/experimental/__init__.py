"""Experimental parts of BayMorph, outside the production paths.

Nothing in the rest of the package imports this subpackage: it enters no
fit, no command and no product until its own validation makes it part of
them. Its modules may need packages that BayMorph does not depend on, and
they import them only when used.
"""
