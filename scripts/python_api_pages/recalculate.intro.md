When data or settings change you do not always have to refit everything. `antecedent.staleness` compares new data with a stored plan and recommends `reuse`, `refresh`, `reidentify` or `refuse` before anything is refitted. It decides and explains; it changes nothing. You then act on it with `rebind` and `estimate`.

The `recalc` modules recalculate selectively. You pass a session and the change, and you get back a result with a receipt that shows which stages were reused and which were recomputed. Each family of routes has its own module. `recalc_capabilities` lists what each one supports.

See [persist, load and migrate](persist.md) for keeping the results you refresh.
