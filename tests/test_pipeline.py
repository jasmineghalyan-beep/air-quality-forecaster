import subprocess


def test_demo_runs():
    # run main.py --demo and expect exit 0
    r = subprocess.run(["python", "main.py", "--demo"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "Station" in r.stdout
