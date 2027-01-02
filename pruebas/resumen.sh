#!/bin/bash
# resumen.sh — junta las tablas de probar_todo.sh: una columna por GPU, solo las filas con
# alguna FALLA (con -a, todas).
cd "$(dirname "$0")/resultados" || exit 1
todas=0; [ "${1:-}" = -a ] && todas=1
python3 - "$todas" <<'EOF'
import glob, sys, os
todas = sys.argv[1] == "1"
cols, filas = [], {}
for t in sorted(glob.glob("*/tabla.txt")):
    col = os.path.dirname(t)
    cols.append(col)
    for l in open(t):
        if l.startswith("#") or l.startswith("ESTADO"):
            if l.startswith("# ") and ("OK," in l): print(f"{col:55s} {l[2:].strip()}")
            continue
        p = l.split()
        if len(p) < 3: continue
        clave = (p[1], " ".join(p[2:-1]))
        filas.setdefault(clave, {})[col] = p[0]
print()
cortos = [c.split("_", 1)[1][:22] for c in cols]
print(f"{'clase':22s} {'prueba':38s} " + " ".join(f"{c:>22s}" for c in cortos))
for (clase, prueba), est in filas.items():
    if todas or any(v != "OK" for v in est.values()):
        print(f"{clase:22s} {prueba[:38]:38s} " + " ".join(f"{est.get(c, '-'):>22s}" for c in cols))
EOF
