p = "/data/InfiniLM/python/infinilm/llm/static_scheduler.py"
s = open(p).read()
old = """                    req.status = RequestStatus.RUNNING
                    self._next_generation += 1
                    req._static_cache_lease_generation = self._next_generation
                    self._leases_by_row[row] = _RowLease(
                        row, self._next_generation, req
                    )"""
new = """                    req.status = RequestStatus.RUNNING
                    req.mamba_cache_index = row
                    self._next_generation += 1
                    req._static_cache_lease_generation = self._next_generation
                    self._leases_by_row[row] = _RowLease(
                        row, self._next_generation, req
                    )"""
if old in s:
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("patched static scheduler mamba_cache_index")
else:
    print("pattern not found", "req.mamba_cache_index = row" in s)
