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

async function request(path, body, timeout, method, after) {
  const headers = token ? { Authorization: "Bearer " + token } : {};
  const init = { headers, cache: "no-store" };
  if (after) headers["X-Frame-Ns"] = after;
  if (method) init.method = method;
  if (timeout) init.signal = AbortSignal.timeout(timeout);
  if (body) {
    init.method = method || "POST";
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
    if (isLive()) {
      if (!Number.isFinite(rad)) return;
      const lim = state.limits_rad[name];
      if (!lim || rad < lim[0] || rad > lim[1]) return;
      liveJoints.set(name, rad);
      queueLiveJoint(name, rad);
      drawAxis(name);
      return;
    }
    invalidate();
    draft.set(name, rad);
    outcome = "";
    failed = false;
    render();
  }
  slider.oninput = () => edit(slider.valueAsNumber);
  value.oninput = () => edit(value.valueAsNumber / factor);
  value.onblur = () => drawAxis(name);
  value.onkeydown = (e) => {
    if (e.key === "Escape") {
      if (!isLive()) {
        invalidate();
        draft.delete(name);
      }
      value.blur();
      render();
    }
    if (e.key === "Enter") value.blur();
  };
  rows.set(name, { axis, slider, track, value });
  parent.append(axis);
}

const sides = ["left", "right"];
const dimensions = ["X", "Y", "Z", "Roll", "Pitch", "Yaw"];
const drafts = new Map(),
  poseCards = new Map(),
  joyCards = new Map(),
  liveJoints = new Map(),
  livePoses = new Map(),
  poseAnchors = new Map(),
  pendingJoints = new Map(),
  pendingArms = new Map();
let armMode = "pose",
  lengthScale = 1000,
  solution = null,
  timer,
  revision = 0,
  liveBusy = false,
  liveInFlight = false,
  liveTimer = null,
  liveErrors = { left: "", right: "" };
const isLive = () => Boolean(state?.live && connected && !sending && !liveBusy);
const frameName = () => $("frame").value;
const scale = (i) => (i < 3 ? lengthScale : factor);
const suffix = (i) => (i < 3 ? (lengthScale === 1 ? "m" : "mm") : unit());
const display = (v, i) => (v * scale(i)).toFixed(scale(i) === 1 ? 5 : 2);
function measured(side, s = state) {
  const p = s?.poses_6dof?.[frameName()]?.[side];
  return p && Number.isFinite(s.positions_rad?.[s.groups?.[side + "_arm"]?.[0]])
    ? [...p.xyz_m, ...p.rpy_rad]
    : null;
}
function livePoseFor(side) {
  const cached = livePoses.get(side);
  if (cached && cached.frame === frameName()) return cached.values;
  const fromState = state?.live_poses_6dof?.[frameName()]?.[side];
  if (fromState) return [...fromState.xyz_m, ...fromState.rpy_rad];
  return measured(side);
}
function syncLiveMirrors(s) {
  if (!s?.live) {
    liveJoints.clear();
    livePoses.clear();
    poseAnchors.clear();
    pendingJoints.clear();
    pendingArms.clear();
    liveErrors = { left: "", right: "" };
    return;
  }
  if (s.live_targets_rad) {
    for (const [j, v] of Object.entries(s.live_targets_rad)) {
      if (!pendingJoints.has(j) && document.activeElement?.id !== j) liveJoints.set(j, v);
    }
  }
  const f = frameName();
  for (const side of sides) {
    const p = s.live_poses_6dof?.[f]?.[side];
    if (p && !pendingArms.has(side) && !joyCards.get(side)?.active) {
      const vals = [...p.xyz_m, ...p.rpy_rad];
      livePoses.set(side, { frame: f, values: vals });
      if (!poseAnchors.has(side) || poseAnchors.get(side).frame !== f) {
        poseAnchors.set(side, { frame: f, values: [...vals] });
      }
    }
  }
}
function invalidate() {
  clearTimeout(timer);
  timer = null;
  revision++;
  solution = null;
}
function queueLiveJoint(name, rad) {
  pendingJoints.set(name, rad);
  scheduleLiveFlush();
}
function queueLiveArm(side, values) {
  pendingArms.set(side, [...values]);
  scheduleLiveFlush();
}
function scheduleLiveFlush() {
  if (liveInFlight || liveTimer != null) return;
  liveTimer = setTimeout(flushLiveTarget, 35);
}
async function flushLiveTarget() {
  liveTimer = null;
  if (liveInFlight || !isLive()) return;
  if (!pendingJoints.size && !pendingArms.size) return;
  const payload = {};
  if (pendingJoints.size) {
    payload.targets_rad = Object.fromEntries(pendingJoints);
    pendingJoints.clear();
  }
  const sentSides = [];
  if (pendingArms.size) {
    payload.frame = frameName();
    payload.arms = {};
    for (const [side, vals] of pendingArms) {
      payload.arms[side] = { xyz_m: vals.slice(0, 3), rpy_rad: vals.slice(3) };
      sentSides.push(side);
    }
    pendingArms.clear();
  }
  liveInFlight = true;
  try {
    const res = await (await request("live/target", payload, 1500)).json();
    const f = frameName();
    for (const side of sentSides) {
      liveErrors[side] = "";
      const p = res.poses_6dof?.[f]?.[side];
      if (p && !pendingArms.has(side)) livePoses.set(side, { frame: f, values: [...p.xyz_m, ...p.rpy_rad] });
    }
    if (res.targets_rad) {
      for (const [j, v] of Object.entries(res.targets_rad)) {
        if (!pendingJoints.has(j)) liveJoints.set(j, v);
      }
    }
    failed = false;
    outcome = "";
  } catch (e) {
    for (const side of sentSides) liveErrors[side] = e.message;
    failed = true;
    outcome = e.message;
  } finally {
    liveInFlight = false;
    if (state) {
      drawPoses();
      drawJoysticks();
      controls();
    }
    if ((pendingJoints.size || pendingArms.size) && isLive()) scheduleLiveFlush();
  }
}
function editPose(side, i, v) {
  if (!Number.isFinite(v)) return;
  if (isLive()) {
    const base = [...(livePoseFor(side) || [0, 0, 0, 0, 0, 0])];
    base[i] = v;
    livePoses.set(side, { frame: frameName(), values: base });
    queueLiveArm(side, base);
    outcome = "";
    failed = false;
    drawPoses();
    drawJoysticks();
    return;
  }
  const values = [...(drafts.get(side) || measured(side))];
  values[i] = v;
  drafts.set(side, values);
  invalidate();
  outcome = "";
  failed = false;
  render();
}
function buildPose(side) {
  const panel = el("div", "block cartesian");
  const head = el("div", "subtitle", "fr3_link8");
  const badge = el("span", "ik", "FK"),
    reset = el("button", "text", "回到反馈");
  reset.onclick = () => {
    if (isLive()) {
      const now = measured(side);
      if (now) {
        livePoses.set(side, { frame: frameName(), values: [...now] });
        poseAnchors.set(side, { frame: frameName(), values: [...now] });
        queueLiveArm(side, now);
        liveErrors[side] = "";
        drawPoses();
      }
      return;
    }
    drafts.delete(side);
    invalidate();
    render();
  };
  head.append(badge, reset);
  panel.append(head);
  const fields = dimensions.map((name, i) => {
    const line = el("div", "poseRow");
    const label = el("label", "", name),
      feedback = el("span", "feedback"),
      input = el("input", "target"),
      slider = el("input", "slider"),
      units = el("small", "");
    input.id = side + "-" + name;
    label.htmlFor = input.id;
    input.type = "number";
    input.step = "any";
    slider.type = "range";
    slider.step = "any";
    slider.setAttribute("aria-label", side + " " + name + " 目标滑块");
    input.oninput = () => editPose(side, i, input.valueAsNumber / scale(i));
    slider.oninput = () => editPose(side, i, slider.valueAsNumber);
    slider.onpointerup = slider.onchange = () => {
      if (isLive()) {
        const cur = livePoseFor(side);
        if (cur) poseAnchors.set(side, { frame: frameName(), values: [...cur] });
      }
    };
    input.onkeydown = (e) => {
      if (e.key === "Escape" && !isLive()) editPose(side, i, measured(side)[i]);
      if (["Escape", "Enter"].includes(e.key)) input.blur();
    };
    input.onblur = () => drawPoses();
    const jog = (direction) => {
      const button = el("button", "jog", direction < 0 ? "−" : "+");
      button.setAttribute("aria-label", side + " " + name + " " + (direction < 0 ? "减" : "加"));
      button.onclick = () => {
        const step = i < 3 ? Number($("stride").value) / 1000 : (Number($("turn").value) * Math.PI) / 180;
        const base = isLive() ? livePoseFor(side)?.[i] : drafts.get(side)?.[i];
        const fallback = measured(side)?.[i];
        const nextVal = (Number.isFinite(base) ? base : fallback) + direction * step;
        editPose(side, i, nextVal);
        if (isLive()) {
          const cur = livePoseFor(side);
          if (cur) poseAnchors.set(side, { frame: frameName(), values: [...cur] });
        }
      };
      return button;
    };
    line.append(label, feedback, slider, jog(-1), input, jog(1), units);
    panel.append(line);
    return { line, feedback, input, slider, units };
  });
  const details = el("details", "solved"),
    bar = el("div", "deltaBar");
  details.append(el("summary", "", "IK · 7 轴目标 / Δ rad"), bar);
  panel.append(details);
  poseCards.set(side, { panel, badge, reset, fields, details, bar });
  return panel;
}

const PLANE_LABELS = {
  xy: { top: "+Y", bottom: "−Y", left: "−X", right: "+X", title: "XY 平动" },
  xz: { top: "+Z", bottom: "−Z", left: "−X", right: "+X", title: "XZ 平面" },
  rp: { top: "+Pitch", bottom: "−Pitch", left: "−Roll", right: "+Roll", title: "Roll-Pitch" },
};
function deadzone(v, dz = 0.08) {
  return Math.abs(v) < dz ? 0 : (Math.sign(v) * (Math.abs(v) - dz)) / (1 - dz);
}
function buildJoystick(side) {
  const panel = el("div", "block joystick");
  panel.hidden = true;
  const head = el("div", "subtitle");
  const planes = el("div", "joyPlanes");
  const badge = el("span", "joyBadge", "待机");
  const card = {
    side,
    panel,
    badge,
    plane: "xy",
    padX: 0,
    padY: 0,
    z: 0,
    yaw: 0,
    active: false,
    inFlight: false,
    lastError: "",
  };
  const planeButtons = {};
  for (const key of ["xy", "xz", "rp"]) {
    const btn = el("button", "", PLANE_LABELS[key].title);
    btn.setAttribute("aria-pressed", String(key === "xy"));
    btn.onclick = () => {
      card.plane = key;
      for (const [k, b] of Object.entries(planeButtons)) b.setAttribute("aria-pressed", String(k === key));
      updatePlaneAxes();
    };
    planeButtons[key] = btn;
    planes.append(btn);
  }
  head.append(planes, badge);
  panel.append(head);

  const grid = el("div", "joyGrid");
  const padWrap = el("div", "joyPadWrap");
  const pad = el("div", "joyPad");
  pad.setAttribute("role", "slider");
  pad.setAttribute("aria-label", side + " 2D 鼠标摇杆");
  const ring = el("div", "joyRing");
  const axTop = el("span", "joyAxis top"),
    axBot = el("span", "joyAxis bottom"),
    axLeft = el("span", "joyAxis left"),
    axRight = el("span", "joyAxis right");
  const knob = el("div", "joyKnob");
  pad.append(ring, axTop, axBot, axLeft, axRight, knob);
  const padLabel = el("span", "joyStickLabel", "拖动摇杆移动");
  padWrap.append(pad, padLabel);

  function updatePlaneAxes() {
    const p = PLANE_LABELS[card.plane];
    axTop.textContent = p.top;
    axBot.textContent = p.bottom;
    axLeft.textContent = p.left;
    axRight.textContent = p.right;
  }
  updatePlaneAxes();

  let padPointer = null;
  function updatePad(e) {
    const rect = pad.getBoundingClientRect();
    const maxR = rect.width / 2 - 19;
    let dx = e.clientX - (rect.left + rect.width / 2);
    let dy = e.clientY - (rect.top + rect.height / 2);
    const dist = Math.hypot(dx, dy);
    if (dist > maxR && dist > 0) {
      dx = (dx / dist) * maxR;
      dy = (dy / dist) * maxR;
    }
    knob.style.transform = `translate(${dx}px, ${dy}px)`;
    card.padX = deadzone(dx / maxR);
    card.padY = deadzone(dy / maxR);
    card.active = true;
  }
  function releasePad() {
    padPointer = null;
    pad.classList.remove("dragging");
    knob.style.transform = "translate(0px, 0px)";
    card.padX = 0;
    card.padY = 0;
    card.active = card.z !== 0 || card.yaw !== 0;
  }
  pad.onpointerdown = (e) => {
    if (!isLive()) {
      card.lastError = "请先点击上方「开始控制」";
      drawJoysticks();
      return;
    }
    e.preventDefault();
    padPointer = e.pointerId;
    pad.setPointerCapture(e.pointerId);
    pad.classList.add("dragging");
    card.lastError = "";
    updatePad(e);
  };
  pad.onpointermove = (e) => {
    if (padPointer !== e.pointerId) return;
    updatePad(e);
  };
  pad.onpointerup = pad.onpointercancel = (e) => {
    if (padPointer === e.pointerId) releasePad();
  };

  function makeRail(field, labelText, ariaLabel) {
    const col = el("div", "joyStickCol");
    const rail = el("div", "joyRail");
    rail.setAttribute("role", "slider");
    rail.setAttribute("aria-label", ariaLabel);
    const thumb = el("div", "joyThumb");
    rail.append(thumb);
    col.append(rail, el("span", "joyStickLabel", labelText));
    let ptr = null;
    function update(e) {
      const rect = rail.getBoundingClientRect();
      const maxY = rect.height / 2 - 14;
      let dy = e.clientY - (rect.top + rect.height / 2);
      dy = Math.max(-maxY, Math.min(maxY, dy));
      thumb.style.transform = `translate(0px, ${dy}px)`;
      card[field] = deadzone(-dy / maxY);
      card.active = true;
    }
    function release() {
      ptr = null;
      rail.classList.remove("dragging");
      thumb.style.transform = "translate(0px, 0px)";
      card[field] = 0;
      card.active = card.padX !== 0 || card.padY !== 0 || card.z !== 0 || card.yaw !== 0;
    }
    rail.onpointerdown = (e) => {
      if (!isLive()) {
        card.lastError = "请先点击上方「开始控制」";
        drawJoysticks();
        return;
      }
      e.preventDefault();
      ptr = e.pointerId;
      rail.setPointerCapture(e.pointerId);
      rail.classList.add("dragging");
      card.lastError = "";
      update(e);
    };
    rail.onpointermove = (e) => {
      if (ptr !== e.pointerId) return;
      update(e);
    };
    rail.onpointerup = rail.onpointercancel = (e) => {
      if (ptr === e.pointerId) release();
    };
    return { col, rail, release };
  }

  const zStick = makeRail("z", "Z 升降", side + " Z 升降摇杆");
  const yawStick = makeRail("yaw", "Yaw 旋转", side + " Yaw 旋转摇杆");
  grid.append(padWrap, zStick.col, yawStick.col);
  const readout = el("div", "joyReadout", "等待位姿反馈…");
  panel.append(grid, readout);

  card.pad = pad;
  card.zRail = zStick.rail;
  card.yawRail = yawStick.rail;
  card.readout = readout;
  card.zero = () => {
    releasePad();
    zStick.release();
    yawStick.release();
  };
  joyCards.set(side, card);
  return panel;
}
function zeroAllJoysticks() {
  for (const c of joyCards.values()) c.zero();
}
window.addEventListener("blur", zeroAllJoysticks);

setInterval(() => {
  if (!isLive() || armMode !== "joy") return;
  const speed = Number($("speedScale")?.value || 1);
  const dt = 0.04;
  const vLin = 0.06 * speed * dt;
  const vAng = 0.35 * speed * dt;
  for (const c of joyCards.values()) {
    if (c.inFlight || (!c.padX && !c.padY && !c.z && !c.yaw)) continue;
    let dx = 0,
      dy = 0,
      dz = c.z * vLin,
      droll = 0,
      dpitch = 0,
      dyaw = c.yaw * vAng;
    if (c.plane === "xy") {
      dx = c.padX * vLin;
      dy = -c.padY * vLin;
    } else if (c.plane === "xz") {
      dx = c.padX * vLin;
      dz += -c.padY * vLin;
    } else {
      droll = c.padX * vAng;
      dpitch = -c.padY * vAng;
    }
    c.inFlight = true;
    const f = frameName();
    request("live/jog", { side: c.side, frame: f, dxyz_m: [dx, dy, dz], drpy_rad: [droll, dpitch, dyaw] }, 1200)
      .then((r) => r.json())
      .then((res) => {
        c.lastError = "";
        liveErrors[c.side] = "";
        const p = res.poses_6dof?.[f]?.[c.side];
        if (p) {
          const vals = [...p.xyz_m, ...p.rpy_rad];
          livePoses.set(c.side, { frame: f, values: vals });
          poseAnchors.set(c.side, { frame: f, values: [...vals] });
        }
        if (res.targets_rad) {
          for (const [j, v] of Object.entries(res.targets_rad)) liveJoints.set(j, v);
        }
        drawJoysticks();
      })
      .catch((e) => {
        c.lastError = e.message;
        drawJoysticks();
      })
      .finally(() => {
        c.inFlight = false;
      });
  }
}, 40);

function drawJoysticks() {
  if (!state?.groups) return;
  const live = isLive();
  for (const [side, c] of joyCards) {
    c.panel.hidden = armMode !== "joy";
    if (armMode !== "joy") continue;
    c.pad.classList.toggle("disabled", !live);
    c.zRail.classList.toggle("disabled", !live);
    c.yawRail.classList.toggle("disabled", !live);
    const cur = live ? livePoseFor(side) : connected ? measured(side) : null;
    if (cur) {
      c.readout.textContent =
        `X ${display(cur[0], 0)}  Y ${display(cur[1], 1)}  Z ${display(cur[2], 2)} ${suffix(0)}  ·  ` +
        `R ${display(cur[3], 3)}  P ${display(cur[4], 4)}  Y ${display(cur[5], 5)} ${suffix(3)}`;
    } else {
      c.readout.textContent = "等待位姿反馈…";
    }
    const err = c.lastError || liveErrors[side];
    c.badge.textContent = err
      ? err.slice(0, 22)
      : !live
        ? "请先点「开始控制」"
        : c.active
          ? "摇杆实时运动中"
          : "实时跟随就绪";
    c.badge.classList.toggle("bad", Boolean(err));
  }
}

function drawPoses() {
  if (!state.groups) return;
  const live = isLive();
  for (const [side, c] of poseCards) {
    c.panel.hidden = armMode !== "pose";
    document.querySelector("." + side + " .direct").hidden = armMode !== "joint";
    if (armMode !== "pose") continue;
    const now = connected ? measured(side) : null,
      target = live ? livePoseFor(side) : drafts.get(side);
    const disabled = !(live || state.sample) || !now || sending;
    c.reset.disabled = (live ? !now : !drafts.get(side)) || sending;
    const anchor = live && poseAnchors.get(side)?.frame === frameName() ? poseAnchors.get(side).values : now;
    c.fields.forEach(({ line, input, feedback, slider, units }, i) => {
      for (const control of line.querySelectorAll("button,input")) control.disabled = disabled;
      units.textContent = suffix(i);
      feedback.textContent = now ? display(now[i], i) : "—";
      const next = target ? target[i] : now?.[i];
      if (document.activeElement !== input) input.value = Number.isFinite(next) ? display(next, i) : "";
      line.classList.toggle("edited", Boolean(!live && target && target[i] !== now?.[i]));
      slider.hidden = !now;
      if (anchor) {
        const span = i < 3 ? 0.1 : Math.PI / 4;
        slider.min = anchor[i] - span;
        slider.max = anchor[i] + span;
        if (document.activeElement !== slider) slider.value = Number.isFinite(next) ? next : anchor[i];
        slider.style.setProperty("--ratio", ((slider.valueAsNumber - anchor[i]) / span + 1) * 50 + "%");
      }
    });
    if (live) {
      const err = liveErrors[side];
      c.badge.textContent = err ? "IK · 受限" : "实时跟随中";
      c.badge.classList.toggle("bad", Boolean(err));
      c.details.hidden = true;
      continue;
    }
    const result = solution?.result,
      info = result?.arms?.[side];
    c.badge.textContent = !now
      ? "等待反馈"
      : !target
        ? "FK · 实测"
        : !result
          ? "IK · 计算中"
          : !result.policy_ok
            ? "IK · 受限"
            : "可达 · Δ " + info.max_delta_rad.toFixed(4) + " rad";
    c.badge.classList.toggle("bad", !!target && !!result && !result.policy_ok);
    c.details.hidden = !info?.reachable || !Object.keys(result.targets_rad).length;
    if (!c.details.hidden)
      c.bar.replaceChildren(
        ...state.groups[side + "_arm"].map((j, i) =>
          el(
            "span",
            "",
            "J" +
              (i + 1) +
              "\n" +
              result.targets_rad[j].toFixed(4) +
              "\nΔ" +
              result.deltas_rad[j].toFixed(4),
          ),
        ),
      );
  }
  $("frame").disabled = armMode === "joint" || (!live && !!drafts.size) || sending;
  for (const id of ["poseMode", "joyMode", "jointMode"])
    $(id).disabled =
      (!live && !!drafts.size) ||
      sending ||
      (!live && sides.some((side) => state.groups[side + "_arm"].some((j) => draft.has(j))));
}
function scheduleIK() {
  if (
    isLive() ||
    !drafts.size ||
    !connected ||
    !state.sample ||
    sending ||
    $("confirm").open ||
    timer != null ||
    solution?.snapshot === state
  )
    return;
  const rev = revision;
  timer = setTimeout(async () => {
    if (!state.sample || $("confirm").open) {
      timer = null;
      return;
    }
    const snapshot = state;
    const arms = Object.fromEntries(
      [...drafts].map(([side, v]) => [side, { xyz_m: v.slice(0, 3), rpy_rad: v.slice(3) }]),
    );
    const body = {
      sample: snapshot.sample,
      frame: frameName(),
      arms,
      hands_rad: Object.fromEntries(draft),
    };
    let result;
    try {
      result = await (await request("ik", body, 2400)).json();
    } catch (e) {
      result = { policy_ok: false, reason: e.message };
    }
    if (rev !== revision) return;
    timer = null;
    if ($("confirm").open || !state.sample) return;
    solution = { snapshot, body, result };
    drawPoses();
    controls();
  }, 120);
}
function setupPoses() {
  const meta = state.calibration;
  $("frame").options[0].disabled = !meta;
  if (meta)
    $("frame").options[0].textContent =
      "头部相机系 cam_head · " + meta.calibrated_at_local.slice(5, 10) + " 标定";
  $("frame").value = meta ? "cam_head" : "arm_base";
  $("frame").onchange = () => {
    if (state?.live) {
      livePoses.clear();
      poseAnchors.clear();
      syncLiveMirrors(state);
    }
    render();
  };
  const modeMap = { poseMode: "pose", joyMode: "joy", jointMode: "joint" };
  for (const [id, mode] of Object.entries(modeMap))
    $(id).onclick = () => {
      zeroAllJoysticks();
      armMode = mode;
      for (const k of Object.keys(modeMap)) $(k).setAttribute("aria-pressed", String(k === id));
      $("jogs").hidden = mode !== "pose";
      $("joySpeed").hidden = mode !== "joy";
      render();
    };
  for (const id of ["mm", "m"])
    $(id).onclick = () => {
      lengthScale = id === "m" ? 1 : 1000;
      for (const k of ["mm", "m"]) $(k).setAttribute("aria-pressed", String(k === id));
      render();
    };
}

const presetBars = new Map();
let handPresets = [],
  presetEdit = null,
  presetSourceSide = "left";
const SIDE_LABELS = { left: "左手", right: "右手", any: "左右通用", both: "双手" };

function currentHandJointValue(joint) {
  let v = isLive() ? liveJoints.get(joint) : draft.get(joint);
  if (!Number.isFinite(v)) v = state?.positions_rad?.[joint];
  const lim = state?.limits_rad?.[joint];
  if (lim && Number.isFinite(v)) v = Math.min(lim[1], Math.max(lim[0], v));
  return v;
}
function captureHandJoints(sideKey, sourceSide) {
  const out = {};
  if (sideKey === "left" || sideKey === "right") {
    for (const j of state.groups[sideKey + "_hand"]) out[j] = currentHandJointValue(j);
  } else if (sideKey === "both") {
    for (const s of sides) {
      for (const j of state.groups[s + "_hand"]) out[j] = currentHandJointValue(j);
    }
  } else {
    const src = sourceSide === "right" ? "right" : "left";
    const prefix = src === "right" ? "r_" : "l_";
    for (const j of state.groups[src + "_hand"]) out[j.slice(prefix.length)] = currentHandJointValue(j);
  }
  return out;
}
function presetTargets(preset, targetSide) {
  if (preset.side !== "any") return { ...preset.joints_rad };
  const prefix = targetSide === "right" ? "r_" : "l_";
  const out = {};
  for (const [k, v] of Object.entries(preset.joints_rad)) out[prefix + k] = v;
  return out;
}
function applyHandPreset(preset, targetSide) {
  if (!preset || !state?.groups) return;
  const targets = presetTargets(preset, targetSide);
  if (isLive()) {
    for (const [j, v] of Object.entries(targets)) {
      liveJoints.set(j, v);
      queueLiveJoint(j, v);
    }
    clearTimeout(liveTimer);
    liveTimer = null;
    flushLiveTarget();
    outcome = "已应用手形预设「" + preset.name + "」" + (preset.note ? "（" + preset.note + "）" : "");
    failed = false;
    render();
    return;
  }
  invalidate();
  for (const [j, v] of Object.entries(targets)) draft.set(j, v);
  outcome = "已载入手形预设「" + preset.name + "」，可点「检查目标」或先点「开始控制」。";
  failed = false;
  render();
}
function drawPresetBars() {
  const editable = Boolean(state && state.mode !== "monitor" && state.mode !== "cameras" && connected && !sending);
  for (const [side, bar] of presetBars) {
    const items = handPresets.filter((p) => p.side === side || p.side === "any" || p.side === "both");
    const key = JSON.stringify(items.map((p) => [p.id, p.name, p.note, p.side]));
    if (bar.renderKey !== key) {
      const prev = bar.select.value;
      bar.select.replaceChildren();
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = items.length ? "选择手形预设 (" + items.length + ")" : "暂无手形预设";
      bar.select.append(emptyOpt);
      for (const p of items) {
        const opt = document.createElement("option");
        opt.value = p.id;
        const tag = p.side === "both" ? "[双] " : p.side === "any" ? "[通] " : "";
        opt.textContent = tag + p.name + (p.note ? " · " + p.note : "");
        opt.title = p.note ? p.name + " — " + p.note : p.name;
        bar.select.append(opt);
      }
      if (items.some((p) => p.id === prev)) bar.select.value = prev;
      else if (items.length) bar.select.value = items[0].id;
      bar.renderKey = key;
    }
    const chosen = items.find((p) => p.id === bar.select.value);
    bar.select.title = chosen ? (chosen.note ? chosen.name + " — " + chosen.note : chosen.name) : "选择手形预设";
    bar.select.disabled = !items.length || !editable;
    bar.applyBtn.disabled = !chosen || !editable;
    bar.saveBtn.disabled = !editable;
    bar.manageBtn.disabled = !editable;
  }
}
async function loadHandPresets() {
  try {
    const res = await (await request("hand_presets", null, 2400)).json();
    handPresets = Array.isArray(res.presets) ? res.presets : [];
    drawPresetBars();
    if ($("presetManager").open) renderPresetManager();
  } catch {
    // Non-fatal in preview or transient disconnect.
  }
}
function openSavePreset(sourceSide, existing = null) {
  presetSourceSide = sourceSide || "left";
  presetEdit = existing;
  $("presetFormError").textContent = "";
  $("presetDialogTitle").textContent = existing ? "编辑手形预设" : "保存手形预设";
  $("presetSaveBtn").textContent = existing ? "保存修改" : "保存预设";
  $("presetName").value = existing ? existing.name : "";
  $("presetNote").value = existing ? existing.note : "";
  $("presetSide").value = existing ? existing.side : presetSourceSide;
  $("presetSide").disabled = Boolean(existing);
  $("presetRecaptureWrap").hidden = !existing;
  $("presetRecapture").checked = false;
  $("presetHint").textContent = existing
    ? "修改名称或备注；勾选下方选项可将关节角度更新为当前手形。"
    : "将保存当前" + (presetSourceSide === "left" ? "左" : "右") + "手（或双手）的关节角度，后续可直接选取。";
  $("presetDialog").showModal();
  $("presetName").focus();
}
function renderPresetManager() {
  const list = $("presetList");
  list.replaceChildren();
  if (!handPresets.length) {
    list.append(el("div", "presetEmpty", "还没有保存任何手形预设，点击右上角「+ 保存当前手形」新建。"));
    return;
  }
  for (const p of handPresets) {
    const row = el("div", "presetItem");
    const info = el("div", "presetInfo");
    const top = el("div", "presetTitleRow");
    top.append(el("strong", "", p.name), el("span", "presetTag", SIDE_LABELS[p.side] || p.side));
    info.append(top, el("div", "presetNoteText", p.note || "无备注"));
    const btns = el("div", "presetBtns");
    if (p.side === "left" || p.side === "any") {
      const b = el("button", "smallBtn", p.side === "any" ? "应用左手" : "应用");
      b.onclick = () => {
        applyHandPreset(p, "left");
        $("presetManager").close();
      };
      btns.append(b);
    }
    if (p.side === "right" || p.side === "any") {
      const b = el("button", "smallBtn", p.side === "any" ? "应用右手" : "应用");
      b.onclick = () => {
        applyHandPreset(p, "right");
        $("presetManager").close();
      };
      btns.append(b);
    }
    if (p.side === "both") {
      const b = el("button", "smallBtn", "应用双手");
      b.onclick = () => {
        applyHandPreset(p, "left");
        $("presetManager").close();
      };
      btns.append(b);
    }
    const editBtn = el("button", "smallBtn", "编辑");
    editBtn.onclick = () => openSavePreset(p.side === "right" ? "right" : "left", p);
    const delBtn = el("button", "smallBtn dangerBtn", "删除");
    delBtn.onclick = async () => {
      try {
        const res = await (await request("hand_presets/" + encodeURIComponent(p.id), null, 2400, "DELETE")).json();
        handPresets = res.presets || [];
        outcome = "已删除手形预设「" + p.name + "」";
        failed = false;
        drawPresetBars();
        if ($("presetManager").open) renderPresetManager();
        controls();
      } catch (e) {
        failed = true;
        outcome = "删除失败：" + e.message;
        controls();
      }
    };
    btns.append(editBtn, delBtn);
    row.append(info, btns);
    list.append(row);
  }
}
$("presetCancel").onclick = () => $("presetDialog").close();
$("presetMgrClose").onclick = () => $("presetManager").close();
$("presetNewFromMgr").onclick = () => openSavePreset("left", null);
$("presetForm").onsubmit = async (e) => {
  e.preventDefault();
  const name = $("presetName").value.trim();
  const note = $("presetNote").value.trim();
  const sideKey = $("presetSide").value;
  if (!name) {
    $("presetFormError").textContent = "请输入手形名称";
    return;
  }
  const joints_rad =
    presetEdit && !$("presetRecapture").checked
      ? presetEdit.joints_rad
      : captureHandJoints(sideKey, presetSourceSide);
  const body = { name, note, side: sideKey, joints_rad };
  if (presetEdit) body.id = presetEdit.id;
  $("presetSaveBtn").disabled = true;
  $("presetFormError").textContent = "";
  try {
    const res = await (await request("hand_presets", body, 2400)).json();
    handPresets = res.presets || [];
    const saved = res.preset;
    $("presetDialog").close();
    drawPresetBars();
    if (saved) {
      for (const [s, bar] of presetBars) {
        if (saved.side === s || saved.side === "any" || saved.side === "both") bar.select.value = saved.id;
      }
      drawPresetBars();
      if ($("presetManager").open) renderPresetManager();
      outcome = "已保存手形预设「" + saved.name + "」" + (saved.note ? "（" + saved.note + "）" : "");
      failed = false;
      controls();
    }
  } catch (err) {
    $("presetFormError").textContent = err.message;
  } finally {
    $("presetSaveBtn").disabled = false;
  }
};

function buildPresetBar(side) {
  const bar = el("div", "presetBar");
  const select = document.createElement("select");
  select.className = "presetSelect";
  select.setAttribute("aria-label", side + " 手形预设");
  const applyBtn = el("button", "smallBtn", "应用");
  applyBtn.setAttribute("aria-label", side + " 应用手形预设");
  const saveBtn = el("button", "smallBtn", "存手形");
  saveBtn.setAttribute("aria-label", side + " 保存当前手形");
  const manageBtn = el("button", "smallBtn", "管理");
  manageBtn.setAttribute("aria-label", side + " 管理手形预设");
  select.onchange = () => drawPresetBars();
  applyBtn.onclick = () => {
    const chosen = handPresets.find((p) => p.id === select.value);
    if (chosen) applyHandPreset(chosen, side);
  };
  saveBtn.onclick = () => openSavePreset(side, null);
  manageBtn.onclick = () => {
    renderPresetManager();
    $("presetManager").showModal();
  };
  bar.append(select, applyBtn, saveBtn, manageBtn);
  presetBars.set(side, { bar, select, applyBtn, saveBtn, manageBtn });
  return bar;
}

function panels() {
  setupPoses();
  $("panels").replaceChildren();
  rows.clear();
  poseCards.clear();
  joyCards.clear();
  presetBars.clear();
  for (const side of ["left", "right"]) {
    const card = el("article", "panel " + side);
    const left = side === "left";
    const title = el("div", "panelhead");
    title.append(
      el("span", "side", left ? "L" : "R"),
      el("span", "", left ? "左侧" : "右侧"),
      el("small", "", "FR3 + Wuji"),
      el("span", "grow"),
      buildPresetBar(side),
    );
    const blocks = el("div", "blocks");
    blocks.append(buildPose(side), buildJoystick(side));
    for (const part of ["arm", "hand"]) {
      const hand = part === "hand";
      const block = hand ? el("details", "block fingers") : el("div", "block direct");
      const sub = el(hand ? "summary" : "div", "subtitle", hand ? "Wuji Hand 2 · 灵巧手" : "机械臂");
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
  if (state.live) return lim;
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
  const live = isLive();
  const changed = !live && draft.has(name);
  const next = live ? (liveJoints.get(name) ?? now) : changed ? draft.get(name) : now;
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
  axis.classList.toggle("changed", changed || (live && Math.abs(next - now) > 0.005));
  axis.classList.toggle("invalid", invalid);
  axis.title = name + " · 反馈 " + fmt(now) + " " + unit();
  value.disabled = slider.disabled =
    !connected ||
    !b ||
    state.mode === "cameras" ||
    state.mode === "monitor" ||
    sending ||
    Boolean(state.error && !live) ||
    state.busy;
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
  if (document.activeElement !== slider) slider.value = Number.isFinite(next) ? next : now;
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
    (state.mode === "cameras"
      ? ""
      : b
        ? "   /   可选 [" + fmt(b[0]) + ", " + fmt(b[1]) + "] " + unit()
        : "   /   缺少限位");
}
function controls() {
  const invalid = [...draft].find(([j, q]) => !valid(j, q));
  const monitor = state?.mode === "monitor";
  const live = Boolean(state?.live);
  const locked = Boolean(state?.locked);
  const canControl = Boolean(state && !monitor && state.mode !== "cameras");
  const dirty = draft.size + drafts.size;
  const ikError = drafts.size && solution?.result.reason;
  const blocked =
    !connected ||
    !state?.sample ||
    sending ||
    !dirty ||
    Boolean(invalid) ||
    (!!drafts.size && !solution?.result.policy_ok);
  $("unlock").hidden = !locked || !canControl;
  $("unlock").disabled = !connected || sending || liveBusy;
  $("liveToggle").hidden = !canControl;
  $("liveToggle").disabled = !connected || sending || liveBusy || (!live && Boolean(state?.busy));
  $("liveToggle").textContent = live ? "停止控制" : "开始控制";
  $("liveToggle").classList.toggle("active", live);
  $("liveFooterBtn").hidden = !live;
  $("liveFooterBtn").disabled = !connected || sending || liveBusy;
  $("liveFooterBtn").classList.toggle("active", live);
  $("reset").hidden = live;
  $("apply").hidden = live;
  $("reset").disabled = !dirty || sending;
  $("apply").disabled = blocked;
  $("send").disabled = blocked;
  $("stop").disabled = !state || monitor;
  if (state?.busy && !sending) {
    $("confirm").close();
    $("zoom").close();
  }
  $("summary").textContent = sending
    ? "正在等待网关反馈"
    : live
      ? "实时控制中 · 拖动滑块或摇杆即时运动"
      : monitor
        ? "只读监视"
        : dirty
          ? drafts.size + " 个末端 · " + draft.size + " 个关节待确认"
          : "待机 · 点击上方「开始控制」进入实时跟随";
  const liveSideErr = liveErrors.left || liveErrors.right;
  const reason = !connected
    ? outcome || "连接中断，已锁定发送"
    : state.error || liveSideErr || ikError || (invalid ? invalid[0] + " 超出可选范围或输入无效" : "");
  const msg =
    stopFailure ||
    (failed && outcome) ||
    reason ||
    outcome ||
    (live
      ? "实时伺服已接管，拖动任意滑块或摇杆将平滑跟随；按 Esc 或「停止控制」可随时暂停。"
      : monitor
        ? "当前连接不会申请控制权。"
        : state?.mode === "demo"
          ? "可点击「开始控制」体验实时滑块与摇杆，或直接单步预览。"
          : "点击「开始控制」进入实时跟随，或拖动后点击「检查目标」单步下发。");
  $("message").textContent = msg;
  $("message").classList.toggle("error", Boolean(stopFailure || reason || failed));
  $("warn").textContent = reason || "";
  detail();
}
function cameraStatus() {
  if (state?.mode !== "cameras") return;
  const count = [...views.values()].filter((v) => !v.btn.disabled).length;
  $("status").className = connected && !paused && count === views.size && count ? "ok" : "";
  $("status").textContent = !connected ? "连接中断" : paused ? "已暂停" : count + " / 3 路在线";
}
function render() {
  if (!state) return;
  syncLiveMirrors(state);
  drawPoses();
  drawJoysticks();
  drawPresetBars();
  scheduleIK();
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
  $("mode").textContent = state.live
    ? "实时控制"
    : { demo: "离线演示", monitor: "只读监视", control: "允许控制" }[state.mode];
  $("status").className = connected && !state.error ? "ok" : "";
  $("status").textContent = !connected
    ? "连接中断"
    : state.error
      ? "反馈异常"
      : state.mode === "demo"
        ? state.live
          ? "演示实时中"
          : "演示就绪"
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
  drafts.clear();
  invalidate();
  outcome = "";
  failed = false;
  render();
};
$("apply").onclick = () => {
  const solved = drafts.size ? solution : null;
  const snapshot = solved?.snapshot || state;
  preview = solved?.body || { sample: state.sample, targets_rad: Object.fromEntries(draft) };
  $("changes").replaceChildren();
  if (solved) {
    $("changes").append(el("strong", "", preview.frame + " · fr3_link8"));
    for (const [side, v] of drafts) {
      const now = measured(side, snapshot);
      $("changes").append(
        el(
          "p",
          "",
          side +
            " · " +
            dimensions
              .map((key, i) => "Δ" + key + " " + display(v[i] - now[i], i) + " " + suffix(i))
              .join("  "),
        ),
      );
    }
  }
  for (const [j, q] of Object.entries(solved?.result.targets_rad || preview.targets_rad)) {
    const line = el("div", "change", j);
    line.append(
      el(
        "strong",
        "",
        fmt(snapshot.positions_rad[j]) +
          " " +
          unit() +
          " → " +
          (solved ? q + " rad" : fmt(q) + " " + unit()),
      ),
    );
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
  invalidate();
  outcome = "";
  render();
  const command = preview;
  state.sample = null;
  try {
    const result = await (await request(command.arms ? "move_pose" : "move", command)).json();
    if (id !== epoch) return;
    draft.clear();
    drafts.clear();
    invalidate();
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
async function toggleLive() {
  if (!state || liveBusy || sending) return;
  zeroAllJoysticks();
  pendingJoints.clear();
  pendingArms.clear();
  clearTimeout(liveTimer);
  liveTimer = null;
  liveBusy = true;
  draft.clear();
  drafts.clear();
  invalidate();
  liveErrors = { left: "", right: "" };
  const stopping = Boolean(state.live);
  outcome = stopping ? "正在停止实时控制…" : "正在开启实时控制…";
  failed = false;
  render();
  try {
    const r = await (await request(stopping ? "live/stop" : "live/start", {})).json();
    state.live = Boolean(r.live);
    state.locked = Boolean(r.locked);
    if (!state.locked) stopFailure = "";
    if (state.live) {
      state.error = "";
      state.live_targets_rad = { ...state.positions_rad };
      state.live_poses_6dof = state.poses_6dof;
      livePoses.clear();
      poseAnchors.clear();
      syncLiveMirrors(state);
      outcome = "实时控制已开启：拖动滑块或鼠标摇杆即可直接运动。";
    } else {
      syncLiveMirrors(state);
      outcome = "已停止实时控制。";
    }
  } catch (e) {
    failed = true;
    outcome = (stopping ? "停止实时控制失败：" : "开启实时控制失败：") + e.message;
  } finally {
    liveBusy = false;
    render();
  }
}
$("liveToggle").onclick = toggleLive;
$("liveFooterBtn").onclick = toggleLive;
$("unlock").onclick = async () => {
  if (!state || liveBusy || sending) return;
  liveBusy = true;
  outcome = "正在解除锁定…";
  failed = false;
  render();
  try {
    await request("unlock", {});
    state.locked = false;
    state.error = "";
    stopFailure = "";
    outcome = "控制已解除锁定。";
  } catch (e) {
    failed = true;
    outcome = "解除锁定失败：" + e.message;
  } finally {
    liveBusy = false;
    render();
  }
};
$("stop").onclick = async () => {
  epoch++;
  zeroAllJoysticks();
  pendingJoints.clear();
  pendingArms.clear();
  clearTimeout(liveTimer);
  liveTimer = null;
  draft.clear();
  drafts.clear();
  invalidate();
  state.sample = null;
  state.live = false;
  failed = false;
  outcome = "正在请求停止";
  render();
  try {
    const r = await (await request("stop", {})).json();
    state.locked = Boolean(r.locked);
    if (!r.locked) outcome = "已停止并清除离线草稿。";
    else if (r.stop_rpc_confirmed) outcome = "网关已确认停止，控制已锁定（可点击「解除锁定」恢复）。";
    else stopFailure = "界面已锁定，未收到停止确认。请核对设备状态。";
  } catch (e) {
    failed = true;
    stopFailure = outcome = "停止未确认，请检查硬件！" + e.message;
  }
  render();
};

function updateZoom(v) {
  if (zoomed !== v.name) return;
  $("large").hidden = v.img.hidden;
  $("largeVideo").hidden = v.video.hidden;
  if (!v.img.hidden) $("large").src = v.src;
  const stream = v.video.hidden ? null : v.video.srcObject;
  if ($("largeVideo").srcObject !== stream) $("largeVideo").srcObject = stream;
  $("caption").textContent = v.error.textContent || labels[v.name] + " · " + v.name;
}
function zoom(view) {
  if (paused || view.btn.disabled || sending || state.busy) return;
  zoomed = view.name;
  updateZoom(view);
  $("zoom").showModal();
}
$("close").onclick = () => $("zoom").close();
$("zoom").onclose = () => {
  zoomed = "";
  $("large").removeAttribute("src");
  $("largeVideo").srcObject = null;
};
function clearImage(v, msg) {
  v.img.hidden = v.video.hidden = true;
  v.error.textContent = msg;
  v.meta.hidden = true;
  if (v.src) URL.revokeObjectURL(v.src);
  v.src = "";
  v.btn.disabled = true;
  updateZoom(v);
  cameraStatus();
}
function displayFrame(v, rtc, width, height) {
  v.img.hidden = rtc;
  v.video.hidden = !rtc;
  v.btn.disabled = v.meta.hidden = false;
  v.error.textContent = "";
  v.meta.textContent = (rtc ? "● WebRTC  " : "● HTTP JPEG  ") + width + " × " + height;
  updateZoom(v);
  cameraStatus();
}

let peer = null, retryAt = 0;
function fallback(pc) {
  if (peer !== pc) return;
  peer = null;
  pc.close();
  retryAt = performance.now() + 10000;
  $("videoNote").textContent = "HTTP JPEG · 3 路";
  for (const v of views.values()) {
    v.track = null;
    if (!paused) {
      v.video.srcObject = null;
      if (!v.video.hidden) clearImage(v, "正在切换 HTTP JPEG…");
    }
  }
}
async function startVideo() {
  if (paused || peer || !state.webrtc_available || !window.RTCPeerConnection ||
      performance.now() < retryAt || $("login").open) return;
  let pc;
  try {
    pc = peer = new RTCPeerConnection({ iceServers: [] });
    const fail = () => fallback(pc);
    const receivers = state.cameras.map(() => pc.addTransceiver("video", { direction: "recvonly" }));
    pc.ontrack = ({track, transceiver}) => {
      if (peer !== pc) return;
      const v = views.get(state.cameras[receivers.indexOf(transceiver)]);
      if (!v) return fail();
      v.track = track;
      v.video.srcObject = new MediaStream([track]);
      v.video.onerror = track.onended = fail;
      track.onmute = () => {
        if (peer === pc && !paused) clearImage(v, "视频流中断");
      };
      v.video.play().catch(() => { if (!paused) fail(); });
    };
    pc.oniceconnectionstatechange = () => {
      if (["failed", "closed", "disconnected"].includes(pc.iceConnectionState)) fail();
    };
    pc.onconnectionstatechange = () => {
      if (peer !== pc) return;
      if (pc.connectionState === "connected") {
        retryAt = 0;
        previewEpoch++;
        $("videoNote").textContent = "WebRTC · 3 路";
        for (const v of views.values()) {
          v.progress = performance.now();
          v.decoded = 0;
        }
      } else if (["failed", "closed", "disconnected"].includes(pc.connectionState)) fail();
    };
    setTimeout(() => { if (pc.connectionState !== "connected") fail(); }, 3500);
    await pc.setLocalDescription(await pc.createOffer());
    if (pc.iceGatheringState !== "complete") {
      await new Promise((resolve) => {
        pc.onicegatheringstatechange = () => {
          if (pc.iceGatheringState === "complete") resolve();
        };
        setTimeout(resolve, 900);
      });
    }
    if (peer !== pc) return;
    const answer = await (await request("webrtc/offer", pc.localDescription.toJSON(), 3000)).json();
    if (peer !== pc) return;
    if (answer.tracks.join() !== state.cameras.join()) return fail();
    await pc.setRemoteDescription(answer);
  } catch {
    if (pc) fallback(pc);
    else retryAt = performance.now() + 10000;
  }
}
function videoHealth() {
  if (paused) return;
  if (peer && !state.webrtc_available) fallback(peer);
  startVideo();
  for (const v of views.values()) {
    const status = state.camera_status?.[v.name];
    if (peer?.connectionState !== "connected") {
      if (status && !status.ok && (!v.src || performance.now() - v.updated > 1200))
        clearImage(v, status.error || "画面不可用");
      continue;
    }
    if (status && !status.ok) {
      clearImage(v, status.error || "画面不可用");
      v.progress = performance.now();
      continue;
    }
    const decoded = v.video.getVideoPlaybackQuality?.().totalVideoFrames ?? v.video.currentTime;
    if (v.track && !v.track.muted && v.video.videoWidth && decoded > v.decoded) {
      v.progress = performance.now();
      v.decoded = decoded;
      if (v.video.hidden || v.width !== v.video.videoWidth || v.height !== v.video.videoHeight) {
        v.width = v.video.videoWidth;
        v.height = v.video.videoHeight;
        displayFrame(v, true, v.width, v.height);
      }
    } else if (performance.now() - v.progress > 2000) {
      fallback(peer);
      break;
    }
  }
}
window.addEventListener("pagehide", () => { if (peer) peer.close(); });

async function frame(v) {
  let delay = 200;
  const current = previewEpoch;
  try {
    // Keep JPEG polling during a reconnect until the peer takes over.
    if (paused || $("login").open || !v.video.hidden || (peer && !retryAt)) return;
    const demo = state.mode === "demo";
    if (demo && !v.img.hidden) return;
    const res = await request("cameras/" + v.name + ".jpg", null, 2600, null, v.last || "0");
    const blob = await res.blob(), stamp = res.headers.get("X-Frame-Ns");
    if (current !== previewEpoch || !v.video.hidden) return;
    if (demo ? stamp !== "demo" : !/^[1-9][0-9]*$/.test(stamp)) {
      clearImage(v, "帧来源或时间戳无效");
      return;
    }
    if (!demo && v.last && BigInt(stamp) <= BigInt(v.last)) {
      if (performance.now() - v.updated > 1200) clearImage(v, "画面未更新");
      delay = 20;
      return;
    }
    const src = URL.createObjectURL(blob);
    const image = new Image();
    image.src = src;
    try {
      await image.decode();
      if (current !== previewEpoch || !v.video.hidden) return;
      if (v.src) URL.revokeObjectURL(v.src);
      v.src = v.img.src = src;
      v.last = stamp;
      v.updated = performance.now();
      displayFrame(v, false, image.naturalWidth, image.naturalHeight);
      delay = 0;
    } finally {
      if (v.src !== src) URL.revokeObjectURL(src);
    }
  } catch (e) {
    if (current === previewEpoch && v.video.hidden && (!v.src || performance.now() - v.updated > 1200))
      clearImage(v, state.camera_status?.[v.name]?.error || "画面不可用 · " + e.message);
  } finally {
    setTimeout(() => frame(v), delay);
  }
}
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (state?.live) {
    toggleLive();
  } else if ((sending || state?.busy) && state?.mode === "control") {
    $("stop").click();
  }
});
function cameras() {
  $("videoNote").textContent = "HTTP JPEG · 3 路";
  $("pause").disabled = false;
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
      video: el("video", ""),
      meta: el("span", "metadata"),
      error: el("span", "frame-error", "正在获取画面…"),
    };
    views.set(name, v);
    v.img.alt = labels[name];
    v.img.hidden = true;
    v.meta.hidden = true;
    v.video.autoplay = v.video.playsInline = v.video.muted = v.video.hidden = true;
    btn.append(v.video, v.img, v.error, tag, expand, v.meta);
    btn.disabled = true;
    btn.onclick = () => zoom(v);
    $("videos").append(btn);
  }
  videoHealth();
  setInterval(videoHealth, 200);
  for (const v of views.values()) frame(v);
}
$("pause").onclick = () => {
  previewEpoch++;
  paused = !paused;
  $("pause").textContent = paused ? "继续预览" : "暂停预览";
  for (const v of views.values()) {
    if (paused) {
      v.video.pause();
      v.meta.textContent = "已暂停";
    } else {
      clearImage(v, "等待新帧…");
      v.progress = performance.now();
      if (v.track) v.video.play().catch(() => { if (peer && !paused) fallback(peer); });
      else v.video.srcObject = null;
    }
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
      (state.robot_id !== data.robot_id ||
        state.mode !== data.mode ||
        Boolean(state.groups) !== Boolean(data.groups) ||
        data.seq <= state.seq)
    ) {
      location.reload();
      return;
    }
    if (!data.sample && solution) invalidate();
    if (state && JSON.stringify(state.calibration) !== JSON.stringify(data.calibration)) {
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
      } else {
        panels();
        loadHandPresets();
      }
      cameras();
    }
    render();
  } catch (e) {
    if (id !== epoch) return;
    connected = false;
    draft.clear();
    drafts.clear();
    invalidate();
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
    setTimeout(
      poll,
      state?.mode === "cameras" ? (state.groups ? 55 : 1000) : state?.mode === "demo" ? 500 : 180,
    );
  }
}
poll();
