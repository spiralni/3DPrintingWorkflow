"""Run a real pipeline job through the desktop app and check the summary."""
import time
from pathlib import Path

import pipeline_app


app = pipeline_app.App()
app.withdraw()
app.vars["mode"].set("photo")
app.vars["source"].set(str(pipeline_app.ROOT / "models" / "mariotest.png"))
app.vars["printer"].set("saturn")
app.vars["width"].set("60")
app.vars["platform"].set("none")
app.vars["validate"].set(True)
app._sync()

app.start()
deadline = time.time() + 600
while time.time() < deadline:
    app.update()
    if app.process.poll() is not None and app.summary is not None:
        break
    time.sleep(0.05)

summary = app.summary
assert summary is not None, "no summary was produced"
print("summary:", summary)
assert summary.get("ok") is True, summary
assert summary.get("output"), summary
output = Path(summary["output"])
assert output.exists(), output
assert summary.get("validated") is True, summary
assert summary.get("report"), summary
assert Path(summary["report"]).exists(), summary["report"]

print("log tail:")
for line in app.log.get("1.0", "end").splitlines()[-4:]:
    print("  ", line)
print("state:", app.state.get())
print("live run ok:", output)
app.destroy()
