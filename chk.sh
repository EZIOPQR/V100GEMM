echo "== nvidia-smi =="
nvidia-smi || echo "nvidia-smi not working"

echo; echo "== loaded kernel modules =="
lsmod | egrep -i '^(nvidia|nouveau)' || echo "no nvidia/nouveau modules loaded"

echo; echo "== which nvidia module dir under /sys/module =="
ls -d /sys/module/nvidia* 2>/dev/null || echo "no /sys/module/nvidia*"

echo; echo "== parameters dirs (if any) =="
ls /sys/module/nvidia*/parameters 2>/dev/null || true

echo; echo "== driver packages (Ubuntu/Debian) =="
dpkg -l | egrep 'nvidia-driver|nvidia-kernel|cuda-driver' || true

echo; echo "== are we inside a container? =="
awk -F/ 'NR==1{print $NF}' /proc/1/cgroup 2>/dev/null || true

