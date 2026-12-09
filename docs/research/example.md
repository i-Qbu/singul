# example research note

This example uses a synthetic scenario.

## experiment and comparison

The scenario compares a fixture with its matching control under identical request conditions.

## pinned environment and inputs

Source revision, executable digest, configuration digest, hardware and input digest are unmeasured in this example.

## raw record and observations

The fixture and control share a request order in this scenario.

## reflection

- why might this have happened? Hypothesis: a shared request order could make the comparison sensitive to reuse.
- did the assumptions influence the result? The fixed order could hide differences that appear when requests arrive in another order.
- were any assumptions wrong? Whether the fixed order represents independent requests is unresolved.
- what does this result suggest? Check the same comparison using independent requests before extending it to workloads with varying request order.

## unresolved points and changed assumptions

Whether the comparison changes with independent requests is unresolved. A repeat with the request order varied is a proposed follow-up.
