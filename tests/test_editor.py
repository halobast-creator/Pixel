from threading import Event
from time import monotonic, sleep

import pytest

tk = pytest.importorskip("tkinter")
from pixel import editor


@pytest.fixture
def window():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    yield root
    if root.tk.call("info", "commands", "."):
        root.destroy()


def wait_until(root, condition):
    end = monotonic() + 3
    while not condition():
        root.update()
        if monotonic() >= end:
            pytest.fail("Timed out waiting for the Tk completion")
        sleep(0.005)


def test_cursor_completion_preserves_suffix_and_undo(window):
    contexts = []

    def predict(prefix):
        contexts.append(prefix)
        return "の続き"

    ui = editor.Editor(window, predict, delay_ms=0)
    ui.body.insert("1.0", "本文末尾")
    ui.body.mark_set("insert", "1.2")
    wait_until(window, lambda: ui.suggestion)
    assert contexts == ["本文"]
    assert ui.accept()
    assert ui.body.get("1.0", "end-1c") == "本文の続き末尾"
    ui.undo()
    assert ui.body.get("1.0", "end-1c") == "本文末尾"


def test_old_result_is_discarded_after_edit(window):
    entered, release = Event(), Event()

    def predict(prefix):
        if prefix == "変更前":
            entered.set()
            release.wait(2)
        return prefix + "の候補"

    ui = editor.Editor(window, predict, delay_ms=0)
    ui.body.insert("1.0", "変更前")
    wait_until(window, entered.is_set)
    ui.body.delete("1.0", "end")
    ui.body.insert("1.0", "変更後")
    release.set()
    wait_until(window, lambda: ui.suggestion == "変更後の候補")
    ui.body.mark_set("insert", "1.0")
    assert not ui.accept()
    assert ui.body.get("1.0", "end-1c") == "変更後"


def test_cancel_close_and_save_retry(window, tmp_path, monkeypatch):
    ui = editor.Editor(window, lambda _: "", delay_ms=100)
    ui.body.insert("1.0", "自分の下書き\n二行目")
    choices = iter((None, True, True))
    monkeypatch.setattr(editor.messagebox, "askyesnocancel", lambda *args, **kw: next(choices))
    target = tmp_path / "下書き.txt"
    paths = iter(("", str(target)))
    monkeypatch.setattr(editor.filedialog, "asksaveasfilename", lambda **kw: next(paths))
    ui.close()
    assert not ui.closed
    ui.close()
    assert not ui.closed
    ui.close()
    assert ui.closed
    assert target.read_bytes() == "自分の下書き\n二行目".encode()
