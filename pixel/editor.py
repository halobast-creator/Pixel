"""An offline Japanese completion editor. Start with pixel-editor --model PATH."""

import argparse
from pathlib import Path
from queue import Empty, Queue
from tempfile import NamedTemporaryFile
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


class Editor:
    def __init__(self, root, predict, delay_ms=320):
        self.root = root
        self.predict = predict
        self.delay = delay_ms / 1000
        self.results = Queue()
        self.revision = 0
        self.state = None
        self.deadline = None
        self.busy = False
        self.suggestion = ""
        self.saved_text = ""
        self.closed = False

        root.title("Pixel 文章エディター")
        root.geometry("760x570")
        root.minsize(460, 350)
        root.configure(background="#f4f6f6")
        root.option_add("*Font", ("Yu Gothic UI", 10))
        panel = tk.Frame(root, bg="#f4f6f6", padx=22, pady=16)
        panel.pack(expand=True, fill="both")
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)

        toolbar = tk.Frame(panel, bg="#f4f6f6")
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        tk.Label(toolbar, text="文章エディター", background="#f4f6f6", foreground="#16353a",
                 font=("Yu Gothic UI", 16, "bold")).pack(side="left")
        for label, command in [("保存…", self.save), ("全文コピー", self.copy_all), ("元に戻す", self.undo)]:
            ttk.Button(toolbar, text=label, command=command, width=9).pack(side="right", padx=(4, 0))

        writing = tk.Frame(panel, highlightbackground="#a4b6b8", highlightthickness=1, bg="white")
        writing.grid(row=1, column=0, sticky="nsew")
        self.body = tk.Text(writing, wrap="char", undo=True, maxundo=-1, borderwidth=0,
                            padx=16, pady=12, background="white", foreground="#183138",
                            insertbackground="#12665f", selectbackground="#b9e3df",
                            font=("Yu Gothic UI", 13), spacing1=2, spacing3=3)
        scroll = ttk.Scrollbar(writing, orient="vertical", command=self.body.yview)
        self.body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.body.pack(expand=True, fill="both")

        card = tk.Frame(panel, bg="#e4efed", padx=13, pady=9)
        card.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        card.columnconfigure(0, weight=1)
        tk.Label(card, text="続きの候補", bg="#e4efed", fg="#325a59",
                 font=("Yu Gothic UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.preview = tk.Label(card, anchor="w", justify="left", bg="#e4efed", fg="#193b38",
                                font=("Yu Gothic UI", 12))
        self.preview.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self.accept_button = ttk.Button(card, text="採用 (Tab)", command=self.accept, state="disabled")
        self.accept_button.grid(row=0, column=1, rowspan=2, padx=(10, 0))
        self.preview.bind("<Configure>", lambda event: self.preview.configure(wraplength=max(40, event.width - 4)))
        self.body.bind("<Tab>", self._tab)
        for event in ("<<Modified>>", "<KeyRelease>", "<ButtonRelease-1>"):
            self.body.bind(event, lambda _: self._refresh(), add=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.body.focus_set()
        self._tick()

    def _refresh(self):
        if self.body.edit_modified():
            self.revision += 1
            self.body.edit_modified(False)
        cursor = self.body.index("insert")
        selected = bool(self.body.tag_ranges("sel"))
        state = (self.revision, cursor, selected)
        if self.state == state:
            return
        self.state = state
        self.suggestion = ""
        self.accept_button.state(["disabled"])
        self.deadline = None
        if selected:
            message = "本文をクリックすると、その位置の続きを表示します。"
        elif cursor == "1.0":
            message = "文章を入力すると候補が表示されます。"
        else:
            message = "候補を準備中…"
            self.deadline = monotonic() + self.delay
        self.preview.configure(text=message)

    def _worker(self, state, prefix):
        # Tk calls stay on the event-loop thread. A closed window never waits for inference.
        try:
            result = self.predict(prefix)
        except Exception as exc:
            self.results.put((state, "", str(exc) or type(exc).__name__))
        else:
            self.results.put((state, result, None))

    def _tick(self):
        if self.closed:
            return
        self._refresh()
        try:
            state, result, failure = self.results.get_nowait()
        except Empty:
            pass
        else:
            self.busy = False
            if state == self.state:
                self.suggestion = result
                if failure is not None:
                    self.preview.configure(text=f"候補を表示できません。{failure}")
                elif result:
                    self.preview.configure(text=result)
                    self.accept_button.state(["!disabled"])
                else:
                    self.preview.configure(text="この位置の候補はありません。")
        if not self.busy and self.deadline is not None and monotonic() >= self.deadline:
            self.deadline = None
            prefix = self.body.get("1.0", "insert")
            self.busy = True
            # Finish any active native Torch call before the interpreter shuts down.
            Thread(target=self._worker, args=(self.state, prefix), daemon=False).start()
        self.timer = self.root.after(50, self._tick)

    def _tab(self, event):
        if not self.accept():
            event.widget.tk_focusNext().focus_set()
        return "break"

    def accept(self):
        self._refresh()
        if not self.suggestion:
            return False
        self.body.edit_separator()
        self.body.insert("insert", self.suggestion)
        self.body.edit_separator()
        self.body.see("insert")
        self.body.focus_set()
        self._refresh()
        return True

    def undo(self):
        try:
            self.body.edit_undo()
        except tk.TclError:
            self.body.bell()
        self.body.focus_set()
        self._refresh()

    def copy_all(self):
        document = self.body.get("1.0", "end-1c")
        if document:
            try:
                self.root.clipboard_clear()
                self.root.clipboard_append(document)
            except tk.TclError as exc:
                messagebox.showerror("コピーできません", str(exc), parent=self.root)

    def save(self):
        path = filedialog.asksaveasfilename(
            parent=self.root, title="本文を保存", defaultextension=".txt",
            filetypes=[("テキスト", "*.txt"), ("すべてのファイル", "*.*")],
        )
        if not path:
            return False
        document = self.body.get("1.0", "end-1c")
        target = Path(path)
        temporary = None
        try:
            # A failed write must leave an existing document intact.
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(document.encode("utf-8"))
            temporary.replace(target)
        except OSError as error:
            messagebox.showerror("保存できません", str(error), parent=self.root)
            return False
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.saved_text = document
        return True

    def close(self):
        if self.body.get("1.0", "end-1c") != self.saved_text:
            choice = messagebox.askyesnocancel("文章エディター", "変更した本文を保存して閉じますか？", parent=self.root)
            if choice is None or (choice and not self.save()):
                return
        self.closed = True
        self.root.after_cancel(self.timer)
        self.root.destroy()


def main():
    import torch
    from .complete import load_bundle
    from .drafting import draft_suggestion

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local model bundle (default: bundled model)")
    args = parser.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    bundle = None

    def predict(prefix):
        nonlocal bundle
        if bundle is None:
            bundle = load_bundle(args.model)
        return draft_suggestion(*bundle, prefix, use_history=True)

    root = tk.Tk()
    Editor(root, predict)
    root.mainloop()


if __name__ == "__main__":
    main()
