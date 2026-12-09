"use strict";

const get = (id) => document.getElementById(id);
const { searchUrl, recommendUrl } = document.body.dataset;
const numbers = new Intl.NumberFormat("fa-IR");
const percent = new Intl.NumberFormat("fa-IR", { style: "percent", maximumFractionDigits: 1 });
const scoreFormat = new Intl.NumberFormat("fa-IR", {
  minimumFractionDigits: 2, maximumFractionDigits: 3,
});
const colors = ["#cd8ce6", "#a98be5", "#87aedf", "#80c7cf", "#a4e2c5"];
const sliders = [...document.querySelectorAll('input[type="range"]')];
let seed = null;
let searchRequest;
let recommendationRequest;
let searchTimer;

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function setStatus(id, message = "", isError = false) {
  const status = get(id);
  status.textContent = message;
  status.classList.toggle("error", isError);
}

function trackLabel(track) {
  const cover = node("span", "record");
  cover.setAttribute("aria-hidden", "true");
  const label = node("span", "track-text");
  const title = node("strong", null, track.title);
  const artists = node("small", null, track.artists.join(" · "));
  title.dir = artists.dir = "auto";
  label.append(title, artists);
  return [cover, label];
}

function setSeed(track) {
  recommendationRequest?.abort();
  seed = track;
  get("seed").hidden = !seed;
  get("seed-title").textContent = seed?.title ?? "";
  get("seed-artists").textContent = seed?.artists.join(" · ") ?? "";
  get("search-results").hidden = true;
  setStatus("search-status");
  setStatus("recommend-status");
  showRecommendations([]);
  get("empty-state").hidden = false;
  get("submit").disabled = !seed;
}

async function search() {
  searchRequest?.abort();
  const query = get("search").value.trim();
  const list = get("search-results");
  list.replaceChildren();
  list.hidden = true;
  if (!query) {
    setStatus("search-status");
    return;
  }
  const request = new AbortController();
  searchRequest = request;
  setStatus("search-status", "در حال جست‌وجو…");
  try {
    const params = new URLSearchParams({ q: query });
    const response = await fetch(`${searchUrl}?${params}`, { signal: request.signal });
    if (!response.ok) throw new Error("Search failed");
    const { tracks } = await response.json();
    if (request.signal.aborted) return;
    for (const track of tracks) {
      const item = node("li");
      const button = node("button");
      button.type = "button";
      button.append(...trackLabel(track));
      button.addEventListener("click", () => {
        setSeed(track);
        get("search").value = "";
        get("submit").focus();
      });
      item.append(button);
      list.append(item);
    }
    list.hidden = !tracks.length;
    setStatus("search-status", tracks.length ? "" : "آهنگی در کاتالوگ پیدا نشد.");
  } catch {
    if (!request.signal.aborted) setStatus("search-status", "جست‌وجو انجام نشد. دوباره امتحان کن.", true);
  }
}

function weights() {
  return Object.fromEntries(sliders.map((slider) => [slider.name, Number(slider.value)]));
}

function refreshWeights() {
  const total = sliders.reduce((sum, slider) => sum + Number(slider.value), 0);
  for (const slider of sliders) {
    const text = percent.format(total ? Number(slider.value) / total : 0);
    slider.nextElementSibling.value = text;
    slider.setAttribute("aria-valuetext", text);
  }
}

function selectedBoolean(id) {
  const value = get(id).value;
  return value === "" ? null : value === "true";
}

function artistNames(id) {
  return get(id).value.split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
}

function showRecommendations(tracks) {
  const list = get("recommendations");
  list.replaceChildren();
  list.hidden = get("track-header").hidden = !tracks.length;
  get("result-count").textContent = tracks.length ? `${numbers.format(tracks.length)} آهنگ` : "";
  for (const track of tracks) {
    const item = node("li");
    const card = node("details");
    const summary = node("summary");
    summary.append(...trackLabel(track), node("span", "score", scoreFormat.format(track.score)));
    const details = node("div", "details-body");
    const bar = node("div", "contribution-bar");
    bar.setAttribute("aria-hidden", "true");
    const legend = node("div", "legend-items");
    sliders.forEach((slider, index) => {
      const ratio = track.score ? track.contributions[slider.name] / track.score : 0;
      const segment = node("span");
      segment.style.width = `${ratio * 100}%`;
      segment.style.backgroundColor = colors[index];
      bar.append(segment);
      const label = node("span", "legend-item");
      const swatch = node("i");
      swatch.style.backgroundColor = colors[index];
      swatch.setAttribute("aria-hidden", "true");
      label.append(swatch, `${slider.dataset.label} ${percent.format(ratio)}`);
      legend.append(label);
    });
    const link = node("a", "track-link", "باز کردن در اسپاتیفای");
    link.href = track.spotify_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    details.append(node("p", "details-label", "سهم هر بُعد از امتیاز شباهت"), bar, legend, link);
    card.append(summary, details);
    item.append(card);
    list.append(item);
  }
}

get("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  clearTimeout(searchTimer);
  search();
});
get("search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchRequest?.abort();
  get("search-results").hidden = true;
  setStatus("search-status");
  searchTimer = setTimeout(search, 250);
});
get("clear-seed").addEventListener("click", () => {
  setSeed(null);
  get("search").focus();
});
sliders.forEach((slider) => slider.addEventListener("input", refreshWeights));
refreshWeights();

get("recommend-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!seed) return;
  const currentWeights = weights();
  if (!Object.values(currentWeights).some(Boolean)) {
    setStatus("recommend-status", "دست‌کم برای یک بُعد وزن انتخاب کن.", true);
    return;
  }
  const request = new AbortController();
  recommendationRequest?.abort();
  recommendationRequest = request;
  get("submit").disabled = true;
  get("empty-state").hidden = true;
  showRecommendations([]);
  setStatus("recommend-status", "در حال یافتن آهنگ‌های مشابه…");
  try {
    const response = await fetch(recommendUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: request.signal,
      body: JSON.stringify({
        track_id: seed.track_id,
        top_k: Number(get("top-k").value),
        weights: currentWeights,
        filters: {
          explicit: selectedBoolean("explicit"),
          remastered: selectedBoolean("remastered"),
          include_artists: artistNames("include-artists"),
          exclude_artists: artistNames("exclude-artists"),
        },
      }),
    });
    if (!response.ok) throw new Error(String(response.status));
    const { recommendations } = await response.json();
    if (request.signal.aborted) return;
    showRecommendations(recommendations);
    setStatus("recommend-status", recommendations.length ? "" : "با این فیلترها آهنگی پیدا نشد.");
  } catch (error) {
    if (!request.signal.aborted) {
      const message = error.message === "400"
        ? "تعداد پیشنهادها، وزن‌ها یا نام هنرمندان را بررسی کن."
        : "دریافت پیشنهادها انجام نشد. دوباره امتحان کن.";
      setStatus("recommend-status", message, true);
    }
  } finally {
    if (!request.signal.aborted) get("submit").disabled = false;
  }
});
