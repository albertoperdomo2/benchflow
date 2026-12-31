# Checkout profiles

Add YAML profiles anywhere under this directory to use them from this BenchFlow checkout.
Match a shipped profile's kind and name to override it. Set `extends` to that same name to inherit its defaults.

Use `bflow profiles list` to see the effective catalog. The [shipped profiles](../src/benchflow/assets/profiles) are included in every wheel.
