"""Planning arithmetic only. No model execution."""

import json
from statistics import median

from six_meter import OUT, rate

songs_hours = 100
throughput = 244.92408163265307 / median(
    json.loads((OUT / "a10.json").read_text())["sub-A10-b8-o10"]
)
label_hours = songs_hours / throughput * 1.25
train_hours = 48
validation_hours = 6
storage_gib = 100 * 3600 * 44100 * 2 * 2 * 4 / 2**30
hours = label_hours + train_hours + validation_hours
compute = hours * 3600 * rate("A10", memory=16)
out = {
    "audio_hours": songs_hours,
    "teacher_realtime": throughput,
    "teacher_gpu_hours": label_hours,
    "training_gpu_hours": train_hours,
    "validation_gpu_hours": validation_hours,
    "total_gpu_hours": hours,
    "compute_usd": compute,
    "cache_gib": storage_gib,
    "storage_month_usd": storage_gib * 0.09,
    "total_usd": compute + storage_gib * 0.09,
}
(OUT / "student.json").write_text(json.dumps(out, indent=2) + "\n")
