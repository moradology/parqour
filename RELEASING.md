# Releasing

## Release verification

Run the [oracle workflow](https://github.com/moradology/parqour/actions/workflows/oracle.yml)
manually on the candidate revision before tagging. Require a successful
**Verify release candidate** job on that same commit and its `v*` tag before
publishing. The job requires the independent comparison to pass and runs
`cargo publish --dry-run`. It does not publish.

Keep reference versions pinned and inputs reproducible. When updating a
reference, review fixture differences and document any tolerance or intentional
deviation alongside the comparison.
