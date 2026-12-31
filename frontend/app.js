const SPEED = 10;
const REFRESH_EVERY = 3;
const $ = (id) => document.getElementById(id);
let queue = [];
let current = null;
let watched = 0;
let views = 0;
let busy = false;

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.status === 204 ? null : response.json();
}

const time = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const percent = (p) => `${(p * 100).toFixed(1)}%`;

function show() {
  current = queue.shift() || null;
  watched = 0;
  $("progress").value = 0;
  $("skip").disabled = $("finish").disabled = !current;
  $("predictions").replaceChildren();
  if (!current) {
    $("title").textContent = "Nothing left to show";
    $("length").textContent = "";
    return;
  }
  const hue = (current.video_id * 47) % 360;
  $("screen").style.background = `linear-gradient(160deg, hsl(${hue} 45% 45%), hsl(${hue + 50} 50% 18%))`;
  $("title").textContent = `Video ${current.video_id}`;
  $("length").textContent = time(current.duration_seconds);
  if (current.score !== null) {
    const rows = {
      "Predicted watch time": time(current.predicted_watch_seconds),
      "Chance of a long view": percent(current.long_view_probability),
      "Chance of a like": percent(current.like_probability),
    };
    for (const [name, value] of Object.entries(rows)) {
      const term = document.createElement("dt");
      const detail = document.createElement("dd");
      term.textContent = name;
      detail.textContent = value;
      $("predictions").append(term, detail);
    }
  }
  $("queue").replaceChildren(...queue.slice(0, 8).map((video) => {
    const item = document.createElement("li");
    item.textContent = `Video ${video.video_id} (${time(video.duration_seconds)})`;
    return item;
  }));
}

async function loadFeed() {
  const hour = new Date().getHours();
  queue = (await request(`/api/feed/${$("user").value}?limit=10&hour=${hour}`)).videos;
  show();
}

async function finish(seconds) {
  if (!current || busy) return;
  busy = true;
  try {
    const history = await request("/api/views", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: Number($("user").value),
        video_id: current.video_id,
        watch_seconds: seconds,
      }),
    });
    $("history").textContent =
      `${history.count} views, ${percent(history.engagement_rate)} were long views`;
    views += 1;
    if (views % REFRESH_EVERY === 0 || !queue.length) await loadFeed();
    else show();
  } catch (error) {
    $("history").textContent = error.message;
  } finally {
    busy = false;
  }
}

async function restart() {
  busy = true;
  try {
    await request(`/api/sessions/${$("user").value}`, { method: "DELETE" });
    views = 0;
    $("history").textContent = "No views in this session yet.";
    await loadFeed();
  } finally {
    busy = false;
  }
}

$("skip").addEventListener("click", () => finish(watched));
$("finish").addEventListener("click", () => finish(current.duration_seconds));
$("reset").addEventListener("click", restart);
$("user").addEventListener("change", restart);

setInterval(() => {
  if (!current || busy || document.hidden) return;
  watched = Math.min(watched + SPEED / 4, current.duration_seconds);
  $("progress").value = watched / current.duration_seconds;
  if (watched >= current.duration_seconds) finish(watched);
}, 250);

(async () => {
  try {
    const users = await request("/api/users");
    $("user").append(...users.map((id) => new Option(id, id)));
    await loadFeed();
  } catch (error) {
    $("title").textContent = error.message;
  }
})();
