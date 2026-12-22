"""Run fan-control/fanctl.sh against a fake hwmon tree and a fake nvidia-smi."""

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

FAN = Path(__file__).resolve().parent.parent / "fan-control"
UI_PC = (FAN / "hosts" / "ui-pc.conf").read_text()


@pytest.fixture
def rig(tmp_path):
    hw = tmp_path / "hw"
    (hw / "hwmon0").mkdir(parents=True)
    (hw / "hwmon4").mkdir()
    (hw / "hwmon0" / "name").write_text("k10temp\n")
    (hw / "hwmon0" / "temp1_input").write_text("60000\n")
    (hw / "hwmon4" / "name").write_text("nct6798\n")
    for p in range(1, 7):
        (hw / "hwmon4" / f"pwm{p}").write_text("128\n")
        (hw / "hwmon4" / f"pwm{p}_enable").write_text("5\n")
    temps = tmp_path / "gpu_temps"
    temps.write_text("50\n48\n")
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/bash\ncat {temps}\n")
    smi.chmod(0o755)
    conf = tmp_path / "ui-pc.conf"
    conf.write_text(UI_PC + "\nINTERVAL=0.1\n")

    class Rig:
        def __init__(self):
            self.tmp, self.conf, self.temps, self.smi = tmp_path, conf, temps, smi
            self.env = {**os.environ, "HWMON_ROOT": str(hw), "NVIDIA_SMI": str(smi)}
            self.proc = None

        def pwm(self, p):
            return int((hw / "hwmon4" / f"pwm{p}").read_text())

        def enable(self, p):
            return int((hw / "hwmon4" / f"pwm{p}_enable").read_text())

        def cpu(self, c):
            (hw / "hwmon0" / "temp1_input").write_text(f"{c * 1000}\n")

        def start(self, *args):
            self.proc = subprocess.Popen(["bash", str(FAN / "fanctl.sh"), *args, str(self.conf)], env=self.env,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        def until(self, cond, timeout=5):
            end = time.time() + timeout
            while time.time() < end:
                if cond():
                    return True
                time.sleep(0.02)
            return False

    r = Rig()
    yield r
    if r.proc and r.proc.poll() is None:
        r.proc.kill()


def test_start_sets_gpu_headers_straight_to_curve_and_stop_hands_back_to_bios(rig):
    rig.start()
    # 50C on the GPU curve (45:77 55:128) is 102; GPU headers jump there, CPU and case headers start at 255
    assert rig.until(lambda: rig.pwm(3) == 102 and rig.pwm(6) == 102)
    assert rig.enable(3) == 1 and rig.enable(1) == 5 and rig.enable(5) == 1 and rig.pwm(5) == 153
    assert rig.until(lambda: rig.pwm(2) <= 245)  # CPU fan slows by 5 per interval
    rig.proc.send_signal(signal.SIGTERM)
    out, err = rig.proc.communicate(timeout=5)
    assert rig.proc.returncode == 0 and err == ""
    for p in (2, 3, 4, 6):
        assert rig.pwm(p) == 255 and rig.enable(p) == 5
    assert rig.enable(5) == 1 and rig.pwm(5) == 153  # fixed header is left as configured


def test_sigterm_does_not_wait_for_a_long_interval(rig):
    rig.conf.write_text(UI_PC)  # real 3 s interval
    rig.start()
    assert rig.until(lambda: rig.pwm(3) == 102)
    t = time.time()
    rig.proc.send_signal(signal.SIGTERM)
    rig.proc.communicate(timeout=5)
    assert time.time() - t < 1.5 and rig.enable(3) == 5


def test_gpu_slows_down_one_unit_per_interval(rig):
    rig.temps.write_text("76\n70\n")
    rig.start()
    assert rig.until(lambda: rig.pwm(3) == 255)
    rig.temps.write_text("40\n40\n")
    assert rig.until(lambda: rig.pwm(3) < 255)
    time.sleep(0.35)
    assert 245 <= rig.pwm(3) < 255  # not straight down to the 77 floor


@pytest.mark.parametrize("failure", ["missing_gpu", "smi_fails", "cpu_unreadable"])
def test_failsafe_drives_all_controlled_headers_to_255(rig, failure):
    rig.start()
    assert rig.until(lambda: rig.pwm(3) == 102 and rig.pwm(2) < 255)
    if failure == "missing_gpu":
        rig.temps.write_text("50\n")
    elif failure == "smi_fails":
        rig.smi.write_text("#!/bin/bash\nexit 1\n")
    else:
        (rig.tmp / "hw" / "hwmon0" / "temp1_input").unlink()
    assert rig.until(lambda: all(rig.pwm(p) == 255 for p in (2, 3, 4, 6)), timeout=1)
    rig.proc.send_signal(signal.SIGTERM)
    _, err = rig.proc.communicate(timeout=5)
    assert "FAIL-SAFE" in err


def test_cpu_panic_and_moving_average(rig):
    rig.cpu(60)
    rig.start()
    assert rig.until(lambda: rig.pwm(2) == 245)
    rig.cpu(85)  # one hot sample: the 15 s average barely moves, so no jump to 110
    assert rig.until(lambda: rig.pwm(2) == 230)
    rig.cpu(93)  # instantaneous panic threshold
    assert rig.until(lambda: rig.pwm(2) == 255)


def test_check_refuses_incomplete_config_and_missing_headers(rig):
    rig.conf.write_text(UI_PC.replace('GPU_HEADERS="3 6"', 'GPU_HEADERS=""'))
    r = subprocess.run(["bash", str(FAN / "fanctl.sh"), "--check", str(rig.conf)], env=rig.env, capture_output=True,
                       text=True)
    assert r.returncode != 0 and "GPU_HEADERS is empty" in r.stderr
    rig.conf.write_text(UI_PC.replace('FIXED="5:153"', 'FIXED="7:153"'))
    r = subprocess.run(["bash", str(FAN / "fanctl.sh"), "--check", str(rig.conf)], env=rig.env, capture_output=True,
                       text=True)
    assert r.returncode != 0 and "no pwm7" in r.stderr
    rig.conf.write_text(UI_PC)
    r = subprocess.run(["bash", str(FAN / "fanctl.sh"), "--check", str(rig.conf)], env=rig.env, capture_output=True,
                       text=True)
    assert r.returncode == 0 and rig.enable(3) == 5  # --check touches nothing


AGENT_PC = (FAN / "hosts" / "agent-pc.conf").read_text()


@pytest.fixture
def hp(tmp_path):
    """agent-pc: hp-wmi offers only pwm1_enable (2 = BIOS auto, 0 = full speed), CPU on coretemp."""
    hw = tmp_path / "hw"
    (hw / "hwmon1").mkdir(parents=True)
    (hw / "hwmon2").mkdir()
    (hw / "hwmon1" / "name").write_text("hp\n")
    (hw / "hwmon1" / "pwm1_enable").write_text("2\n")
    (hw / "hwmon2" / "name").write_text("coretemp\n")
    (hw / "hwmon2" / "temp1_input").write_text("45000\n")
    temps = tmp_path / "gpu_temps"
    temps.write_text("59\n")
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/bash\ncat {temps}\n")
    smi.chmod(0o755)
    conf = tmp_path / "agent-pc.conf"
    conf.write_text(AGENT_PC + "\nINTERVAL=0.1\nSWITCH_HOLD=0\n")

    class Hp:
        def __init__(self):
            self.tmp, self.conf, self.temps, self.smi = tmp_path, conf, temps, smi
            self.env = {**os.environ, "HWMON_ROOT": str(hw), "NVIDIA_SMI": str(smi)}
            self.proc = None

        def enable(self):
            return int((hw / "hwmon1" / "pwm1_enable").read_text())

        def set_enable(self, v):
            (hw / "hwmon1" / "pwm1_enable").write_text(f"{v}\n")

        def cpu(self, c):
            (hw / "hwmon2" / "temp1_input").write_text(f"{c * 1000}\n")

        def start(self):
            self.proc = subprocess.Popen(["bash", str(FAN / "fanctl.sh"), str(self.conf)], env=self.env,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        def stop(self):
            self.proc.send_signal(signal.SIGTERM)
            return self.proc.communicate(timeout=5)

    h = Hp()
    yield h
    if h.proc and h.proc.poll() is None:
        h.proc.kill()


def until(cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_switch_mode_full_when_hot_auto_after_hysteresis(hp):
    hp.start()
    time.sleep(0.4)
    assert hp.enable() == 2  # 59C: left to the BIOS
    hp.temps.write_text("70\n")
    assert until(lambda: hp.enable() == 0)
    hp.temps.write_text("65\n")  # between OFF (62) and ON (70): stays at full speed
    time.sleep(0.4)
    assert hp.enable() == 0
    hp.temps.write_text("62\n")
    assert until(lambda: hp.enable() == 2)
    out, err = hp.stop()
    assert hp.proc.returncode == 0 and err == ""
    assert "to full speed" in out and "back to BIOS auto" in out


def test_switch_mode_holds_full_speed(hp):
    hp.conf.write_text(AGENT_PC + "\nINTERVAL=0.1\nSWITCH_HOLD=2\n")
    hp.temps.write_text("75\n")
    hp.start()
    assert until(lambda: hp.enable() == 0)
    hp.temps.write_text("50\n")
    time.sleep(0.8)
    assert hp.enable() == 0  # still inside the hold
    assert until(lambda: hp.enable() == 2, timeout=4)


def test_switch_mode_cpu_panic_and_reassert(hp):
    hp.start()
    time.sleep(0.3)
    hp.cpu(90)
    assert until(lambda: hp.enable() == 0)
    hp.set_enable(2)  # something else (the BIOS, a person) flips it back
    assert until(lambda: hp.enable() == 0)
    hp.cpu(45)
    assert until(lambda: hp.enable() == 2)


@pytest.mark.parametrize("failure", ["missing_gpu", "smi_fails", "cpu_unreadable"])
def test_switch_mode_failsafe_is_full_speed_and_exit_hands_back_to_auto(hp, failure):
    hp.start()
    time.sleep(0.3)
    assert hp.enable() == 2
    if failure == "missing_gpu":
        hp.temps.write_text("\n")
    elif failure == "smi_fails":
        hp.smi.write_text("#!/bin/bash\nexit 1\n")
    else:
        (hp.tmp / "hw" / "hwmon2" / "temp1_input").unlink()
    assert until(lambda: hp.enable() == 0, timeout=1)
    _, err = hp.stop()
    assert "FAIL-SAFE" in err and hp.enable() == 2


def test_switch_mode_check(hp):
    r = subprocess.run(["bash", str(FAN / "fanctl.sh"), "--check", str(hp.conf)], env=hp.env, capture_output=True,
                       text=True)
    assert r.returncode == 0 and "switch mode" in r.stdout and hp.enable() == 2
    hp.conf.write_text(AGENT_PC.replace("SWITCH_OFF=62", "SWITCH_OFF=75"))
    r = subprocess.run(["bash", str(FAN / "fanctl.sh"), "--check", str(hp.conf)], env=hp.env, capture_output=True,
                       text=True)
    assert r.returncode != 0 and "must be below" in r.stderr
    hp.conf.write_text(AGENT_PC.replace("SWITCH_HEADER=1", "SWITCH_HEADER=2"))
    r = subprocess.run(["bash", str(FAN / "fanctl.sh"), "--check", str(hp.conf)], env=hp.env, capture_output=True,
                       text=True)
    assert r.returncode != 0 and "no pwm2_enable" in r.stderr


HARNESS_PC = (FAN / "hosts" / "harness-pc.conf").read_text()


def test_harness_pc_never_below_half_full_by_68c_and_full_on_exit(tmp_path):
    """harness-pc: nct6799 without pwm5, four P100s that fell off the bus at 80-84C."""
    hw = tmp_path / "hw"
    nct, k10 = hw / "hwmon2", hw / "hwmon3"
    nct.mkdir(parents=True)
    k10.mkdir()
    (nct / "name").write_text("nct6799\n")
    for p in (1, 2, 3, 4, 6, 7):
        (nct / f"pwm{p}").write_text("255\n")
        (nct / f"pwm{p}_enable").write_text("0\n")  # what gpufans leaves: manual at 255 reads back as 0
    (k10 / "name").write_text("k10temp\n")
    (k10 / "temp1_input").write_text("45000\n")
    temps = tmp_path / "gpu_temps"
    temps.write_text("37\n40\n39\n38\n")
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/bash\ncat {temps}\n")
    smi.chmod(0o755)
    conf = tmp_path / "harness-pc.conf"
    conf.write_text(HARNESS_PC + "\nINTERVAL=0.1\n")
    env = {**os.environ, "HWMON_ROOT": str(hw), "NVIDIA_SMI": str(smi)}

    def read(name):  # fanctl's `echo >` truncates first, so a read can land between the truncate and the write
        while not (s := (nct / name).read_text().strip()):
            time.sleep(0.005)
        return int(s)

    def pwm(p):
        return read(f"pwm{p}")

    def enable(p):
        return read(f"pwm{p}_enable")

    r = subprocess.run(["bash", str(FAN / "fanctl.sh"), "--check", str(conf)], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "gpu=[6] cpu=[] mixed=[1 2 4]" in r.stdout
    proc = subprocess.Popen(["bash", str(FAN / "fanctl.sh"), str(conf)], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        assert until(lambda: pwm(6) == 128)  # 40C: the GPU header goes straight to its 50% floor, no lower
        assert all(enable(p) == 1 and pwm(p) == 255 for p in (3, 7))  # fixed at full speed
        assert all(128 <= pwm(p) <= 255 and enable(p) == 1 for p in (1, 2, 4))  # mixed start at 255
        temps.write_text("37\n40\n39\n")  # a card fell off the bus
        assert until(lambda: pwm(6) == 255, timeout=1)
        temps.write_text("37\n40\n39\n38\n")
        assert until(lambda: pwm(6) < 255)
        temps.write_text("37\n40\n68\n38\n")  # one card at 68C: every controlled header at full speed
        assert until(lambda: all(pwm(p) == 255 for p in (1, 2, 4, 6)), timeout=1)
        temps.write_text("37\n40\n39\n38\n")
        assert until(lambda: pwm(6) < 255)  # slowing down again when the service is stopped
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=5)
        assert proc.returncode == 0 and "FAIL-SAFE" in err
        # AUTO_ENABLE=0: exit leaves every header at full speed rather than on the BIOS curves
        assert all(pwm(p) == 255 and enable(p) == 0 for p in (1, 2, 4, 6))
        assert all(enable(p) == 1 and pwm(p) == 255 for p in (3, 7))
    finally:
        if proc.poll() is None:
            proc.kill()
