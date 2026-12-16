"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text = "") => {
  const item = document.createElement(tag);
  item.className = cls;
  item.textContent = text;
  return item;
};
const rows = new Map(),
  views = new Map(),
  draft = new Map();
const labels = { cam_head: "头部", cam_wrist_left: "左腕", cam_wrist_right: "右腕" };
let token = "",
  factor = 1,
  state = null,
  connected = false,
  paused = false,
  previewEpoch = 0,
  expiry = null,
  sending = false,
  selected = "";
let preview = null,
  stopFailure = "";
let zoomed = "",
  outcome = "",
  failed = false,
  epoch = 0;

const fmt = (rad) => (rad * factor).toFixed(factor === 1 ? 3 : 2);
const unit = () => (factor === 1 ? "rad" : "°");

async function request(path, body, timeout) {
  const headers = token ? { Authorization: "Bearer " + token } : {};
  const init = { headers, cache: "no-store" };
  if (timeout) init.signal = AbortSignal.timeout(timeout);
  if (body) {
    init.method = "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch("/api/v1/" + path, init);
  if (response.status === 401) {
    if (token) $("authError").textContent = "令牌无效，请重新输入。";
    token = "";
    if (!$("login").open) $("login").showModal();
    throw Error("需要访问令牌");
  }
  if (!response.ok) throw Error((await response.json()).error || response.statusText);
  return response;
}
$("login").oncancel = (e) => e.preventDefault();
$("auth").onsubmit = (e) => {
  e.preventDefault();
  token = $("token").value.trim();
  $("token").value = "";
  $("login").close();
};

function addAxis(parent, name, label) {
  const axis = el("div", "axis");
  const track = el("div", "track");
  const slider = el("input", "slider");
  const value = el("input", "value");
  slider.type = "range";
  slider.step = "any";
  slider.setAttribute("aria-label", name + " 目标滑块");
  value.type = "number";
  value.step = "any";
  value.id = name;
  value.setAttribute("aria-label", name);
  if (label) {
    const tag = el("label", "", label);
    tag.htmlFor = name;
    axis.append(tag);
  }
  track.append(slider, el("i", ""));
  axis.append(track, value);
  axis.onfocusin = axis.onmouseenter = () => {
    selected = name;
    detail();
  };
  function edit(rad) {
    draft.set(name, rad);
    outcome = "";
    failed = false;
    drawAxis(name);
    controls();
  }
  slider.oninput = () => edit(slider.valueAsNumber);
  value.oninput = () => edit(value.valueAsNumber / factor);
  value.onblur = () => drawAxis(name);
  value.onkeydown = (e) => {
    if (e.key === "Escape") {
      draft.delete(name);
      value.blur();
      render();
    }
    if (e.key === "Enter") value.blur();
  };
  rows.set(name, { axis, slider, track, value });
  parent.append(axis);
}

function panels() {
  $("panels").replaceChildren();
  rows.clear();
  for (const side of ["left", "right"]) {
    const card = el("article", "panel " + side);
    const left = side === "left";
    const title = el("div", "panelhead");
    title.append(
      el("span", "side", left ? "L" : "R"),
      el("span", "", left ? "左侧" : "右侧"),
      el("small", "", "FR3 + Wuji Hand 2"),
      el("span", "grow"),
      el("small", "", "27 DOF"),
    );
    const blocks = el("div", "blocks");
    for (const part of ["arm", "hand"]) {
      const hand = part === "hand";
      const block = el("div", "block");
      const sub = el("div", "subtitle", hand ? "灵巧手" : "机械臂");
      sub.append(el("span", part + "Status", hand ? "20 JOINTS" : "7 JOINTS"));
      const grid = el("div", part);
      const names = state.groups[side + "_" + part];
      if (hand) {
        for (const column of ["", "J1", "J2", "J3", "J4"]) grid.append(el("span", "column", column));
      }
      names.forEach((name, i) => {
        if (hand && i % 4 === 0)
          grid.append(el("span", "finger", ["拇指", "食指", "中指", "无名指", "小指"][i / 4]));
        addAxis(grid, name, hand ? "" : "J" + (i + 1));
      });
      block.append(sub, grid);
      blocks.append(block);
    }
    card.append(title, blocks);
    $("panels").append(card);
  }
  $("axes").textContent = rows.size + " 轴";
}

function bounds(name) {
  const lim = state.limits_rad[name];
  if (!lim) return null;
  const val = state.positions_rad[name],
    step = state.max_step_rad;
  return step ? [Math.max(lim[0], val - step), Math.min(lim[1], val + step)] : lim;
}
function valid(name, rad) {
  const b = bounds(name);
  return b && Number.isFinite(rad) && rad >= b[0] && rad <= b[1];
}
function drawAxis(name) {
  const { axis, slider, value, track } = rows.get(name);
  const now = state.positions_rad[name],
    b = bounds(name);
  const changed = draft.has(name),
    next = changed ? draft.get(name) : now;
  if (state.mode === "cameras") {
    value.disabled = slider.disabled = true;
    value.placeholder = "—";
    if (!connected || !Number.isFinite(now)) {
      value.value = "";
      track.hidden = true;
      axis.title = name + " · 暂无新反馈";
      axis.classList.remove("invalid");
      return;
    }
  }
  const invalid = !valid(name, next);
  axis.classList.toggle("changed", changed);
  axis.classList.toggle("invalid", invalid);
  axis.title = name + " · 反馈 " + fmt(now) + " " + unit();
  value.disabled = slider.disabled =
    !connected || !b || state.mode === "cameras" || state.mode === "monitor" || sending || Boolean(state.error) || state.busy;
  if (document.activeElement !== value) value.value = Number.isFinite(next) ? fmt(next) : "";
  if (!b || b[0] >= b[1]) {
    track.hidden = true;
    return;
  }
  track.hidden = false;
  const [lo, hi] = b;
  const pct = (x) => 100 * Math.min(1, Math.max(0, (x - lo) / (hi - lo))) + "%";
  slider.min = lo;
  slider.max = hi;
  value.min = lo * factor;
  value.max = hi * factor;
  slider.value = Number.isFinite(next) ? next : now;
  slider.style.setProperty("--ratio", pct(slider.valueAsNumber));
  track.style.setProperty("--now", pct(now));
}
function detail() {
  if (!selected || !state) return;
  if (state.mode === "cameras" && (!connected || !Number.isFinite(state.positions_rad[selected]))) {
    $("focus").textContent = selected + " · 暂无新反馈";
    return;
  }
  const b = bounds(selected);
  $("focus").textContent =
    selected +
    "  ·  反馈 " +
    fmt(state.positions_rad[selected]) +
    " " +
    unit() +
    (state.mode === "cameras" ? "" : b ? "   /   可选 [" + fmt(b[0]) + ", " + fmt(b[1]) + "] " + unit() : "   /   缺少限位");
}
function controls() {
  const invalid = [...draft].find(([j, q]) => !valid(j, q));
  const monitor = state?.mode === "monitor";
  const blocked = !connected || !state?.sample || sending || !draft.size || Boolean(invalid);
  $("reset").disabled = !draft.size || sending;
  $("apply").disabled = blocked;
  $("send").disabled = blocked;
  $("stop").disabled = !state || monitor;
  if (state?.busy && !sending) {
    $("confirm").close();
    $("zoom").close();
  }
  $("summary").textContent = sending
    ? "正在等待网关反馈"
    : monitor
      ? "只读监视"
      : draft.size
        ? draft.size + " 个关节待确认"
        : "未修改目标";
  const reason = !connected
    ? outcome || "连接中断，已锁定发送"
    : state.error || (invalid ? invalid[0] + " 超出可选范围或输入无效" : "");
  const msg =
    stopFailure ||
    (failed && outcome) ||
    reason ||
    outcome ||
    (monitor
      ? "当前连接不会申请控制权。"
      : state?.mode === "demo"
        ? "仅修改离线数据，示例帧不会跟随变化。"
        : "调整滑块或输入目标值，确认后发送一次。");
  $("message").textContent = msg;
  $("message").classList.toggle("error", Boolean(stopFailure || reason || failed));
  $("warn").textContent = reason || "";
  detail();
}
function cameraStatus() {
  if (state?.mode !== "cameras") return;
  const count = [...views.values()].filter((v) => v.src && !v.img.hidden).length;
  $("status").className = connected && !paused && count === views.size && count ? "ok" : "";
  $("status").textContent = !connected ? "连接中断" : paused ? "已暂停" : count + " / 3 路在线";
}
function render() {
  if (!state) return;
  $("mode").className = "badge " + state.mode;
  if (state.mode === "cameras") {
    $("mode").textContent = "只读预览";
    cameraStatus();
    if (state.groups) {
      const live = connected ? Object.keys(state.positions_rad).length : 0;
      $("axes").textContent = live + " / " + rows.size + " 轴有反馈";
      $("connection").textContent = "只读 · 未申请控制权";
      for (const name of rows.keys()) drawAxis(name);
      for (const group of Object.keys(state.groups)) {
        const age = state.group_age_s[group];
        const label = document.querySelector("." + group.replace("_", " .") + "Status");
        label.textContent = connected && Number.isFinite(age) ? Math.round(age * 1000) + " ms" : "等待反馈";
      }
      detail();
    }
    return;
  }
  $("mode").textContent = { demo: "离线演示", monitor: "只读监视", control: "允许控制" }[state.mode];
  $("status").className = connected && !state.error ? "ok" : "";
  $("status").textContent = !connected
    ? "连接中断"
    : state.error
      ? "反馈异常"
      : state.mode === "demo"
        ? "演示就绪"
        : state.robot_id + " · " + Math.round(state.age_s * 1000) + " ms";
  $("connection").textContent =
    state.mode === "demo" ? "OFFLINE · 54 DOF" : "STATOR / " + state.robot_id + " · #" + state.seq;
  for (const name of rows.keys()) drawAxis(name);
  controls();
}
for (const u of ["rad", "deg"])
  $(u).onclick = () => {
    factor = u === "deg" ? 180 / Math.PI : 1;
    for (const k of ["rad", "deg"]) $(k).setAttribute("aria-pressed", String(k === u));
    render();
  };
$("reset").onclick = () => {
  draft.clear();
  outcome = "";
  failed = false;
  render();
};
$("apply").onclick = () => {
  preview = { sample: state.sample, targets_rad: Object.fromEntries(draft) };
  $("changes").replaceChildren();
  for (const [j, q] of draft) {
    const line = el("div", "change", j);
    line.append(el("strong", "", fmt(state.positions_rad[j]) + " → " + fmt(q) + " " + unit()));
    $("changes").append(line);
  }
  const demo = state.mode === "demo";
  $("send").textContent = demo ? "应用到演示" : "确认发送";
  $("note").textContent = demo
    ? "只更新本地演示值。"
    : "将向 " + state.robot_id + " 发送一次绝对关节目标。请确认工作区无人，并留在硬件急停旁。";
  $("confirm").showModal();
};
$("cancel").onclick = () => $("confirm").close();
$("send").onclick = async () => {
  $("confirm").close();
  const id = ++epoch;
  sending = true;
  outcome = "";
  render();
  const command = preview;
  state.sample = null;
  try {
    const result = await (await request("move", command)).json();
    if (id !== epoch) return;
    draft.clear();
    failed = false;
    outcome = result.demo
      ? "已应用到离线演示。"
      : "已核对反馈 · " + result.worst_joint + " 误差 " + result.error_rad.toFixed(5) + " rad";
  } catch (e) {
    if (id === epoch) {
      failed = true;
      outcome = "未确认执行结果，请检查反馈。" + e.message;
    }
  } finally {
    sending = false;
    if (id === epoch) epoch++;
    state.sample = null;
    render();
  }
};
$("stop").onclick = async () => {
  epoch++;
  draft.clear();
  state.sample = null;
  failed = false;
  outcome = "正在请求停止";
  render();
  try {
    const r = await (await request("stop", {})).json();
    if (!r.locked) outcome = "已清除离线草稿。";
    else if (r.stop_rpc_confirmed) outcome = "网关已确认停止，控制已锁定。";
    else stopFailure = "界面已锁定，未收到停止确认。请核对设备状态。";
  } catch (e) {
    failed = true;
    stopFailure = outcome = "停止未确认，请检查硬件！" + e.message;
  }
  render();
};

function zoom(view) {
  if (!view.src || sending || state.busy) return;
  zoomed = view.name;
  $("large").hidden = false;
  $("large").src = view.src;
  $("caption").textContent = labels[view.name] + " · " + view.name;
  $("zoom").showModal();
}
$("close").onclick = () => $("zoom").close();
$("zoom").onclose = () => {
  zoomed = "";
  $("large").removeAttribute("src");
};
function clearImage(v, msg) {
  v.img.hidden = true;
  v.error.textContent = msg;
  v.meta.hidden = true;
  if (zoomed === v.name) {
    $("large").hidden = true;
    $("caption").textContent = msg;
  }
  if (v.src) URL.revokeObjectURL(v.src);
  v.src = "";
  v.btn.disabled = true;
  cameraStatus();
}
async function frame(v) {
  if (!paused && !$("login").open) {
    const current = previewEpoch;
    try {
      const res = await request("cameras/" + v.name + ".jpg", null, 2600);
      const blob = await res.blob(),
        stamp = res.headers.get("X-Frame-Ns");
      if (current !== previewEpoch) return;
      const demo = state.mode === "demo";
      if (demo ? stamp !== "demo" : !/^[1-9][0-9]*$/.test(stamp)) {
        clearImage(v, "帧来源或时间戳无效");
        return;
      }
      if (!demo && v.last && BigInt(stamp) <= BigInt(v.last)) {
        if (performance.now() - v.updated > 1200) clearImage(v, "画面未更新");
        return;
      }
      v.last = stamp;
      v.updated = performance.now();
      const src = URL.createObjectURL(blob);
      if (v.src) URL.revokeObjectURL(v.src);
      v.src = src;
      v.img.src = src;
      v.img.hidden = false;
      v.btn.disabled = false;
      v.error.textContent = "";
      if (zoomed === v.name) {
        $("large").hidden = false;
        $("large").src = src;
        $("caption").textContent = labels[v.name] + " · " + v.name;
      }
    } catch (e) {
      if (current === previewEpoch) clearImage(v, "画面不可用 · " + e.message);
    } finally {
      if (state.mode !== "demo") setTimeout(() => frame(v), v.src ? 100 : 1000);
    }
  } else if (state.mode !== "demo") setTimeout(() => frame(v), 350);
}
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && (sending || state?.busy) && state?.mode === "control") {
    $("stop").click();
  }
});
function cameras() {
  const demo = state.mode === "demo";
  $("videoNote").textContent = demo ? "MuJoCo 静态示例" : "RGB · 3 路";
  $("pause").disabled = demo;
  for (const [index, name] of state.cameras.entries()) {
    const btn = el("button", "view " + (name === "cam_head" ? "head" : ""));
    const tag = el("span", "label", labels[name]);
    tag.append(el("small", "", "0" + (index + 1)));
    const expand = el("span", "expand");
    expand.innerHTML = '<svg><use href="#expand"/></svg>';
    const v = {
      btn,
      name,
      src: "",
      img: el("img", ""),
      meta: el("span", "metadata"),
      error: el("span", "frame-error", "正在获取画面…"),
    };
    views.set(name, v);
    v.img.alt = labels[name];
    v.img.hidden = true;
    v.meta.hidden = true;
    v.img.onload = () => {
      v.meta.textContent =
        (demo ? "示例  " : paused ? "已暂停  " : "") + v.img.naturalWidth + " × " + v.img.naturalHeight;
      v.meta.hidden = false;
      cameraStatus();
    };
    v.img.onerror = () => clearImage(v, "图像解码失败");
    btn.append(v.img, v.error, tag, expand, v.meta);
    btn.disabled = true;
    btn.onclick = () => zoom(v);
    $("videos").append(btn);
    frame(v);
  }
}
$("pause").onclick = () => {
  previewEpoch++;
  paused = !paused;
  $("pause").textContent = paused ? "继续预览" : "暂停预览";
  for (const v of views.values()) {
    if (paused && v.src) v.meta.textContent = "已暂停";
    if (!paused) clearImage(v, "等待新帧…");
  }
  if (paused) $("zoom").close();
  cameraStatus();
};
async function poll() {
  const id = epoch;
  try {
    if ($("login").open) return;
    const started = performance.now();
    const data = await (await request("state", null, 2400)).json();
    if (id !== epoch) return;
    if (
      state &&
      (state.robot_id !== data.robot_id || state.mode !== data.mode || Boolean(state.groups) !== Boolean(data.groups) || data.seq <= state.seq)
    ) {
      location.reload();
      return;
    }
    state = data;
    if (data.mode === "cameras" && data.groups) {
      clearTimeout(expiry);
      const expire = () => {
        if (state !== data) return;
        const elapsed = (performance.now() - started) / 1000;
        let next = Infinity;
        for (const [group, age] of Object.entries(data.group_age_s)) {
          const remaining = state.max_age_s - age - elapsed;
          if (remaining <= 0) {
            for (const name of state.groups[group]) delete state.positions_rad[name];
            delete state.group_age_s[group];
          } else next = Math.min(next, remaining);
        }
        if (Number.isFinite(next)) expiry = setTimeout(expire, Math.ceil(next * 1000));
        if (rows.size) render();
      };
      expire();
    }
    if (!connected && !sending) {
      outcome = "";
      failed = false;
    }
    connected = true;
    if (!views.size) {
      if (state.mode === "cameras") {
        if (state.groups) {
          document.body.classList.add("telemetry");
          $("jointHeading").querySelector("h2").textContent = "关节反馈";
          panels();
        } else {
          document.body.classList.add("preview");
          $("previewInfo").hidden = false;
        }
      } else panels();
      cameras();
    }
    render();
  } catch (e) {
    if (id !== epoch) return;
    connected = false;
    draft.clear();
    $("confirm").close();
    outcome = e.message;
    failed = true;
    if (state) render();
    else {
      $("message").textContent = outcome;
      $("status").textContent = "连接失败";
    }
  } finally {
    // Superseded replies must never terminate feedback polling.
    setTimeout(poll, state?.mode === "cameras" ? (state.groups ? 55 : 1000) : state?.mode === "demo" ? 500 : 180);
  }
}
poll();
