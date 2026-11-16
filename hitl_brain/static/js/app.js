/* Brain-label HITL: single-user correction of SAM2 brain masks.
 * Canvas/tools/metrics are reused from Eyelid_HITL_experiment; this file replaces
 * its experiment orchestrator (no blinding, sessions, GT scoring or effort rating).
 * Flow: pick an item -> initial = saved correction if any, else out-of-fold U-Net
 * -> edit -> 保存 (status corrected) or 除外 (status excluded) -> next. */
(function (HITL) {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const api = async (url, opts) => {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(`${url} -> ${r.status} ${await r.text()}`);
    return r.json();
  };
  const KEY = "brain";

  class App {
    constructor() {
      this.config = null; this.classByKey = {}; this.active = KEY;
      this.items = []; this.idx = 0; this.cur = null;
      this.view = null; this.metrics = null; this.tools = null;
      this.showRef = true; this._refNodes = []; this._busy = false; this._loadSeq = 0;
      // which polygon the edit started from: "unet" (out-of-fold U-Net) | "sam2" (old label)
      this.source = "unet";
      this._stash = {};      // last edited state per source, restored when switching back
      this._srcHist = {};    // tools history index -> source (keeps Ctrl+Z/Y in sync)
    }

    async init() {
      this.config = await api("/api/config");
      this.config.classes.forEach((c) => (this.classByKey[c.key] = c));
      this.view = new HITL.CanvasView("canvas");
      this.metrics = new HITL.Metrics();
      this.view.metrics = this.metrics;
      this.tools = new HITL.ToolController(this.view, this.metrics, this);
      this._buildSidebar(); this._bindToolbar(); this._hookHistory();
      setInterval(() => { this.updateOps();
        const sel = this.tools.selected || null;
        if (sel !== this._lastSel) { this._lastSel = sel; this._renderPolyList(); } }, 300);
      await this.refreshList();
      const first = this.items.findIndex((it) => !it.status);
      await this.load(first >= 0 ? first : 0);
    }

    async refreshList() {
      this.items = await api("/api/items");
      const ul = $("item-list"); ul.innerHTML = "";
      let done = 0;
      this.items.forEach((it, i) => {
        if (it.status) done++;
        const li = document.createElement("li");
        li.className = (it.status || "") + (i === this.idx ? " current" : "");
        li.innerHTML = `<span>${i + 1}. ${it.image.replace(".png", "")}</span>` +
          `<span class="st">${it.status === "corrected" ? "✔" : it.status === "excluded" ? "✕" : ""} ${it.cv_dice.toFixed(2)}</span>`;
        li.onclick = () => this.load(i);
        ul.appendChild(li);
      });
      $("done-count").textContent = `${done} / ${this.items.length} 完了`;
    }

    async load(i) {
      if (i < 0 || i >= this.items.length) return;
      const seq = ++this._loadSeq;
      this.idx = i;
      $("loading-overlay").classList.remove("hidden");
      const it = await api(`/api/item/${i}`);
      if (seq !== this._loadSeq) return;
      this.cur = it;
      await this.view.loadImage(`/image/${i}?v=${Date.now()}`, it.width, it.height);
      if (seq !== this._loadSeq) return;
      this._clearRef();
      this.source = it.saved ? (it.initial_source || "unet") : "unet";
      this._stash = {};
      this._render(it.saved || this._base(this.source));
      this._drawRef();
      this.tools.pushInitial();
      this._srcHist = { [this.tools.hidx]: this.source };
      this._updateSourceUI();
      this.tools.setTool("select");
      this.setActiveClass(KEY);
      this.metrics.reset(); this.metrics.setActiveClass(KEY);
      $("note").value = it.note || "";
      $("progress").textContent = `${i + 1} / ${this.items.length}`;
      $("item-name").textContent =
        `${it.image}  Dice ${it.cv_dice.toFixed(3)}` + (it.fold >= 0 ? `  fold ${it.fold}` : "") +
        (it.status ? `  [${it.status === "corrected" ? "保存済" : "除外済"}]` : "");
      $("status").textContent = "";
      $("loading-overlay").classList.add("hidden");
      document.querySelectorAll("#item-list li").forEach((li, j) =>
        li.classList.toggle("current", j === i));
      const cur = document.querySelectorAll("#item-list li")[i];
      if (cur) cur.scrollIntoView({ block: "nearest" });
      this.onChange();
    }

    _render(ann) {
      const c = this.classByKey[KEY];
      (ann[KEY] || []).forEach((p) => this.view.addPolygon(KEY, c.color, p));
      this.view.layer.batchDraw();
    }

    /* read-only dashed outline of the old SAM2 label */
    _drawRef() {
      this._clearRef();
      if (!this.showRef || !this.cur) return;
      const s = this.view.scale;
      (this.cur.reference[KEY] || []).forEach((d) => {
        const flat = []; d.forEach((p) => flat.push(p[0], p[1]));
        const n = new Konva.Line({ points: flat, closed: true, stroke: "#64d2ff",
          strokeWidth: 1.5 / s, dash: [6 / s, 4 / s], listening: false });
        this.view.world.add(n); this._refNodes.push(n);
      });
      this.view.layer.batchDraw();
    }
    _clearRef() {
      this._refNodes.forEach((n) => n.destroy()); this._refNodes = [];
      if (this.view) this.view.layer.batchDraw();
    }

    _base(src) { return src === "sam2" ? this.cur.reference : this.cur.initial; }
    _srcName(src) { return src === "sam2" ? (this.config.ref_label || "旧ラベル（SAM2）") : (this.config.init_label || "U-Net（新）"); }

    resetToInitial() {
      this.view.clearShapes();
      this._render(this._base(this.source));
      this.tools.commit(); this.onChange();
      $("status").textContent = `${this._srcName(this.source)} の元ポリゴンに戻しました（未保存）`;
    }

    /* switch the starting polygon U-Net <-> old SAM2 label. The edits made on the
       current source are stashed and come back when switching back; the switch is
       also one undo step (Ctrl+Z restores the previous source and its shapes). */
    switchSource() {
      if (!this.cur) return;
      const to = this.source === "unet" ? "sam2" : "unet";
      this._stash[this.source] = this.view.getAnnotation();
      this.source = to;
      this.view.clearShapes();
      const back = this._stash[to];
      this._render(back || this._base(to));
      this.tools.commit(); this.onChange();
      this._updateSourceUI();
      $("status").textContent = `元ポリゴンを ${this._srcName(to)} に切り替えました` +
        (back ? "（前回の編集内容を復元）" : "") + "。戻すにはもう一度押すか Ctrl+Z";
    }

    _updateSourceUI() {
      const b = $("source-btn");
      b.textContent = `元を ${this._srcName(this.source === "unet" ? "sam2" : "unet")} に切替`;
      b.classList.toggle("sam2", this.source === "sam2");
      $("source-label").textContent = `元: ${this._srcName(this.source)}`;
    }

    /* keep this.source in step with the tools' undo history */
    _hookHistory() {
      const t = this.tools;
      const commit = t.commit.bind(t), undo = t.undo.bind(t), redo = t.redo.bind(t);
      const sync = () => {
        let src = null;
        for (let h = t.hidx; h >= 0 && src === null; h--) if (h in this._srcHist) src = this._srcHist[h];
        if (src && src !== this.source) {
          this.source = src; this._updateSourceUI();
          $("status").textContent = `元ポリゴン: ${this._srcName(src)}（undo/redo）`;
        }
      };
      t.commit = () => {
        commit();
        Object.keys(this._srcHist).forEach((k) => { if (+k > t.hidx) delete this._srcHist[k]; });
        this._srcHist[t.hidx] = this.source;
      };
      t.undo = () => { undo(); sync(); };
      t.redo = () => { redo(); sync(); };
    }

    async save(status) {
      if (this._busy || !this.cur) return;
      const annotation = this.view.getAnnotation();
      if (status === "corrected" && !(annotation[KEY] || []).length) {
        $("status").textContent = "ポリゴンがありません（脳が無い・不適切なら［除外］）"; return;
      }
      this._busy = true;
      $("status").textContent = "保存中…";
      try {
        const r = await api("/api/submit", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ idx: this.idx, status, initial_source: this.source,
            annotation: { [KEY]: annotation[KEY] || [] },
            metrics: this.metrics.snapshot(), note: $("note").value }),
        });
        await this.refreshList();
        const msg = status === "corrected"
          ? `保存（初期との Dice ${r.dice_final_vs_initial}、${this._srcName("sam2")}との Dice ${r.dice_final_vs_sam2}）`
          : "除外として保存";
        const nxt = this.items.findIndex((it, j) => j > this.idx && !it.status);
        await this.load(nxt >= 0 ? nxt : Math.min(this.idx + 1, this.items.length - 1));
        $("status").textContent = msg;
      } catch (e) {
        $("status").textContent = "保存エラー: " + e.message;
      } finally { this._busy = false; }
    }

    /* ---- sidebar / toolbar ---- */
    _buildSidebar() {
      const ul = $("class-list"); ul.innerHTML = "";
      this.config.classes.forEach((c) => {
        const li = document.createElement("li");
        li.className = "class-item"; li.dataset.key = c.key;
        li.innerHTML = `<span class="swatch" style="background:${c.color}"></span>
           <span class="name">${c.name}</span><span class="kind">多角形</span>
           <span class="count">0</span>`;
        li.onclick = () => {
          this.setActiveClass(c.key);
          const ex = this.view.shapesOf(c.key);
          if (ex.length) { this.tools.setTool("select"); this.tools.select(ex[0]); }
          else { this.tools.setTool("polygon"); this.tools.deselect(); }
        };
        ul.appendChild(li);
      });
    }

    _bindToolbar() {
      document.querySelectorAll("#toolbar .tool").forEach((b) =>
        (b.onclick = () => this.tools.setTool(b.dataset.tool)));
      $("undo").onclick = () => this.tools.undo();
      $("redo").onclick = () => this.tools.redo();
      $("delete").onclick = () => this.tools.deleteContext();
      $("fit").onclick = () => { this.view.fit(); this._drawRef(); };
      $("maximize").onclick = () => { this.view.maximize(); this._drawRef(); };
      const fillBtn = $("fill");
      fillBtn.classList.toggle("active", this.view.showFill);
      fillBtn.onclick = () => { this.view.setShowFill(!this.view.showFill);
        fillBtn.classList.toggle("active", this.view.showFill); };
      const refBtn = $("ref");
      refBtn.classList.toggle("active", this.showRef);
      refBtn.onclick = () => { this.showRef = !this.showRef;
        refBtn.classList.toggle("active", this.showRef); this._drawRef(); };
      const br = $("brightness"), ct = $("contrast");
      const applyBr = () => { $("brightness-val").textContent = br.value; this.view.setBrightness(+br.value / 100); };
      const applyCt = () => { $("contrast-val").textContent = ct.value; this.view.setContrast(+ct.value); };
      br.oninput = applyBr; ct.oninput = applyCt;
      $("reset-adjust").onclick = () => { br.value = 0; ct.value = 0; applyBr(); applyCt(); };
      $("submit-btn").onclick = () => this.save("corrected");
      $("exclude-btn").onclick = () => this.save("excluded");
      $("reset-btn").onclick = () => this.resetToInitial();
      $("source-btn").onclick = () => this.switchSource();
      $("add-island-btn").onclick = () => this.addIsland();
      $("prev-btn").onclick = () => this.load(this.idx - 1);
      $("next-btn").onclick = () => this.load(this.idx + 1);
      $("next-todo-btn").onclick = () => {
        const n = this.items.findIndex((it, j) => j > this.idx && !it.status);
        const m = n >= 0 ? n : this.items.findIndex((it) => !it.status);
        if (m >= 0) this.load(m); else $("status").textContent = "未完了の画像はありません";
      };
      // keep the dashed reference line width constant while zooming
      this.view.container.addEventListener("wheel", () => setTimeout(() => this._drawRef(), 0));
      document.addEventListener("keydown", (e) => {
        if (e.target.tagName === "INPUT") return;
        if (e.key === ",") this.load(this.idx - 1);
        else if (e.key === ".") this.load(this.idx + 1);
      });
    }

    onChange() {
      const n = this.view.shapesOf(KEY).length;
      document.querySelectorAll(".class-item .count").forEach((el) => (el.textContent = n));
      this._renderPolyList();
    }

    /* list of the brain polygons (main + islands): click = select that polygon
       (the canvas itself never selects shapes, so this is how islands are edited) */
    _renderPolyList() {
      const ul = $("poly-list"); if (!ul) return;
      const area = (pts) => { let a = 0; for (let i = 0; i < pts.length; i++) {
        const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length]; a += x1 * y2 - x2 * y1; }
        return Math.abs(a) / 2; };
      const shapes = this.view.shapesOf(KEY);
      ul.innerHTML = "";
      shapes.forEach((sh, i) => {
        const li = document.createElement("li");
        li.className = "poly-item" + (this.tools && this.tools.selected === sh ? " active" : "");
        li.innerHTML = `<span>${i === 0 ? "本体" : "飛び地"} #${i + 1}</span>` +
          `<span class="mono small">${Math.round(area(sh.points))} px</span>`;
        li.onclick = () => { this.tools.setTool("select"); this.tools.select(sh);
          this.view.layer.batchDraw(); this._renderPolyList(); };
        ul.appendChild(li);
      });
    }

    addIsland() {
      this.setActiveClass(KEY);
      this.tools.deselect();
      this.tools.setTool("polygon");
      this.setHint("飛び地を描く：クリックで点を打ち、最初の点付近クリック / ダブルクリック / Enter で閉じる（Esc で取消）");
    }
    setHint(t) { $("hint").textContent = t; this.updateOps(); }
    setActiveClass(key) {
      this.active = key; this.metrics.setActiveClass(key);
      document.querySelectorAll(".class-item").forEach((li) =>
        li.classList.toggle("active", li.dataset.key === key));
    }
    classMeta(key) { return this.classByKey[key]; }
    activeClass() { return this.active; }

    updateOps() {
      const el = $("ops-panel"); if (!el || !this.tools) return;
      const t = this.tools, rows = [];
      const add = (k, v) => rows.push([k, v]);
      if (t.draft) {
        add("クリック", "点を打つ"); add("最初の点 / ダブルクリック / Enter", "閉じて確定"); add("Esc", "取消");
      } else if (t.extend) {
        add("クリック", "点を追加"); add("ダブルクリック / Enter", "確定"); add("Esc", "取消");
      } else if (t.tool === "polygon") {
        add("クリック", "新しいポリゴンの1点目"); add("V", "選択ツールへ");
      } else if (t.vselMulti) {
        add("ドラッグ / 矢印", `選択中 ${t.vselMulti.idx.length} 点を移動`); add("Delete", "まとめて削除");
      } else if (t.vsel) {
        add("ドラッグ / 矢印", "頂点を移動"); add("Backspace / Delete", "頂点を削除");
      } else if (t.selected) {
        add("頂点をドラッグ", "移動"); add("辺の中点をドラッグ", "点を追加");
        add("Ctrl+ドラッグで囲む", "複数点を選択 → 移動 / 削除");
        add("Shift+クリック", "点を続けて追加"); add("🗑 / Delete", "ポリゴンごと削除");
      } else {
        add("右の［大脳］", "ポリゴンを選ぶ"); add("ドラッグ / ホイール", "移動 / 拡大縮小");
      }
      add(", / .", "前 / 次の画像"); add("Ctrl+Z / Ctrl+Y", "元に戻す / やり直し");
      const html = rows.map((r) => `<tr><td class="k">${r[0]}</td><td>${r[1]}</td></tr>`).join("");
      if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    const app = new App(); HITL.app = app;
    app.init().catch((e) => { document.body.insertAdjacentHTML("afterbegin",
      `<pre style="color:#f66">初期化エラー: ${e.message}</pre>`); console.error(e); });
  });
})(window.HITL = window.HITL || {});
