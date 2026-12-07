"""Emit a Colab cell that unpacks the lab code into /content/lab, then runs extra lines."""
import base64, io, sys, tarfile
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in ("data.py", "models.py", "common.py", "train.py", "test_data.py", "jax_train.py"):
        t.add(f)
b64 = base64.b64encode(buf.getvalue()).decode()
extra = sys.argv[1] if len(sys.argv) > 1 else ""
print(f'''import base64, io, tarfile, os
os.makedirs("/content/lab", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}")), mode="r:gz").extractall("/content/lab")
os.chdir("/content/lab"); print("unpacked", os.listdir("."))
{extra}''')
