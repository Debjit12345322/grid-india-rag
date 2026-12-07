import re, subprocess
p = "results/audit.md"
lines = open(p).read().splitlines()
for i, l in enumerate(lines):
    m = re.match(r"\| (\d+) \| `(.+?)` \| (.+?) \| (.+?) \| *\|$", l)
    if not m: continue
    n, path, where, val = m.groups()
    subprocess.run(["open", path])
    print(f"\n#{n}  {where}  ->  expect {val}")
    a = input("matches? (y / n / s=skip / q=quit): ").strip().lower()
    if a == "q": break
    if a == "s": continue
    if a == "n": a = "n (file says " + input("value in file: ").strip() + ")"
    lines[i] = l.rstrip(" |") + f" | {a} |"
    open(p, "w").write("\n".join(lines) + "\n")
print("\n".join(x for x in lines if x.startswith("| ")))
