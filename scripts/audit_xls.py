import re, pandas as pd
p = "results/audit.md"
lines = open(p).read().splitlines()
for i, l in enumerate(lines):
    m = re.match(r"\| (\d+) \| `(.+?\.xls)` \| (.+?) \| (.+?) \|", l)
    if not m: continue
    n, path, where, val = m.groups()
    t = float(val); tol = 0.051 if "." in val else 0.5
    print(f"\n#{n}  {where}  ->  expect {val}")
    hits = 0
    for sh, df in pd.read_excel(path, sheet_name=None, header=None).items():
        for (r, c), x in df.stack().items():
            try: v = float(x)
            except (TypeError, ValueError): continue
            if not abs(v - t) <= tol: continue
            row = [str(y) for y in df.iloc[r] if isinstance(y, str)][:3]
            col = [str(df.iat[k, c]) for k in range(r-1, -1, -1) if isinstance(df.iat[k, c], str)][:2]
            print(f"   sheet '{sh}'  row: {row}  column: {col}  cell = {x}")
            hits += 1
            if hits >= 5: break
    if not hits: print("   value NOT FOUND in the file")
    a = input("right row and column? (y / n): ").strip().lower()
    lines[i] = re.sub(r"\| [^|]*\|$", f"| {a} (cell check) |", l)
    open(p, "w").write("\n".join(lines) + "\n")
