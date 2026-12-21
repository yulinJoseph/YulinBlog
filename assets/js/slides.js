// Reuse Hugo's pre-rendered HTML, including the KaTeX and MathML markup.
document.addEventListener("DOMContentLoaded", async () => {
  const player = document.getElementById("slides");
  const article = document.querySelector(".post-single > .post-content");
  if (!player || !article || !window.Reveal) return;

  const stage = player.querySelector(".deck-stage");
  const pages = stage.querySelector(".slides");
  const picker = player.querySelector("select");
  const prev = player.querySelector("[data-prev]");
  const next = player.querySelector("[data-next]");
  const read = player.querySelector("[data-read]");
  const present = player.querySelector("[data-present]");
  const groups = [];
  let group = [];
  // Only top-level thematic breaks count. Code fences and block quotes stay intact.
  for (const node of article.children) {
    if (node.matches("hr")) {
      if (group.length) groups.push(group);
      group = [];
    } else group.push(node);
  }
  if (group.length) groups.push(group);
  if (!groups.length) return;

  groups.forEach((nodes, index) => {
    const page = document.createElement("section");
    const body = document.createElement("div");
    body.className = "deck-body";
    body.append(...nodes.map(node => node.cloneNode(true)));
    body.querySelectorAll(".anchor").forEach(anchor => anchor.remove());
    body.querySelectorAll("[id]").forEach(node => node.removeAttribute("id"));
    // Let a horizontal drag scroll a wide equation instead of advancing a slide.
    body.querySelectorAll(".katex").forEach(math => math.setAttribute("data-prevent-swipe", ""));
    const title = [...body.querySelectorAll("h1,h2")].map(h => h.textContent).join(" · ");
    picker.add(new Option(`${index + 1}. ${title || body.textContent.trim().slice(0, 50)}`, index));
    page.append(body);
    pages.append(page);
  });

  const deck = new Reveal(stage, {
    embedded: true, width: "100%", height: "100%", margin: 0, center: false,
    controls: false, progress: false, keyboard: false, scrollActivationWidth: 0,
    overview: false, touch: true, transitionSpeed: "fast",
    transition: matchMedia("(prefers-reduced-motion: reduce)").matches ? "none" : "slide"
  });

  const reading = () => player.classList.contains("reading");
  const presenting = () => player.classList.contains("presenting");
  const position = () => deck.getIndices().h;
  // Adapt dense slides to the available space without shrinking mobile text.
  function fit() {
    const page = deck.getCurrentSlide();
    if (!page || !page.clientHeight) return;
    const body = page.querySelector(".deck-body");
    body.style.removeProperty("font-size");
    const size = parseFloat(getComputedStyle(body).fontSize);
    for (let step = 1; step <= 5 && page.scrollHeight > page.clientHeight + 1; step++) {
      const smaller = Math.max(16, size * (1 - step * .05));
      if (smaller >= size) break;
      body.style.fontSize = smaller + "px";
    }
  }
  function update() {
    const i = position();
    prev.disabled = i === 0;
    next.disabled = i === groups.length - 1;
    picker.selectedIndex = i;
    player.querySelector(".deck-picker span").textContent = `${i + 1} / ${groups.length}`;
    player.style.setProperty("--progress", (i + 1) / groups.length);
    deck.getCurrentSlide().scrollTop = 0;
    fit();
  }

  function setReading(value) {
    player.classList.toggle("reading", value);
    article.hidden = !value;
    read.querySelector("span").textContent = value ? "Slides" : "Article";
    if (!value) { deck.layout(); fit(); }
  }

  function followHash() {
    const match = location.hash.match(/^#slide-(\d+)$/);
    // Keep existing links to Markdown headings usable.
    setReading(!!location.hash && !match && location.hash !== "#top");
    if (match) deck.slide(Math.max(0, Math.min(groups.length, Number(match[1])) - 1));
  }

  article.before(player);
  player.hidden = false;
  // While the stage is hidden, Reveal's resize event can recursively trigger
  // its own window resize handler because the calculated scale is NaN.
  stage.addEventListener("resize", event => event.stopPropagation());
  try {
    await deck.initialize();
  } catch (error) {
    player.hidden = true;
    console.error(error);
    return;
  }
  followHash();
  update();
  window.addEventListener("hashchange", followHash);
  deck.on("slidechanged", () => {
    update();
    history.replaceState(null, "", "#slide-" + (position() + 1));
  });
  prev.onclick = () => deck.prev();
  next.onclick = () => deck.next();
  picker.onchange = () => {
    deck.slide(picker.selectedIndex);
    stage.focus({ preventScroll: true });
  };
  read.onclick = () => {
    setReading(!reading());
    history.replaceState(null, "", reading() ? "#article" : "#slide-" + (position() + 1));
  };

  function setPresenting(value) {
    player.classList.toggle("presenting", value);
    present.querySelector("span").textContent = value ? "Exit" : "Present";
    present.title = value ? "Exit (Esc)" : "Present (F)";
    if (value) stage.focus({ preventScroll: true });
    else present.focus({ preventScroll: true });
    deck.layout();
  }
  present.onclick = () => {
    if (reading()) read.click();
    if (document.fullscreenElement === player) document.exitFullscreen();
    else if (presenting()) setPresenting(false);
    else {
      setPresenting(true);
      // The fixed player also works where native fullscreen is unavailable.
      player.requestFullscreen?.().catch(() => {});
    }
  };
  document.addEventListener("fullscreenchange", () => {
    if (presenting()) setPresenting(document.fullscreenElement === player);
  });
  stage.addEventListener("load", fit, true);
  document.fonts.ready.then(fit);
  document.fonts.addEventListener("loadingdone", fit);
  new ResizeObserver(() => {
    if (!reading()) { deck.layout(); fit(); }
  }).observe(stage);
  document.addEventListener("keydown", event => {
    if (reading() || event.altKey || event.ctrlKey || event.metaKey ||
        event.target.closest("input,textarea,select,[contenteditable]")) return;
    const actions = {
      ArrowLeft: prev.onclick, PageUp: prev.onclick,
      ArrowRight: next.onclick, PageDown: next.onclick,
      Home: () => deck.slide(0), End: () => deck.slide(groups.length - 1),
      f: present.onclick
    };
    if (presenting()) actions.Escape = present.onclick;
    if (!event.target.closest("button,a")) actions[" "] = next.onclick;
    if (Object.hasOwn(actions, event.key)) {
      event.preventDefault();
      actions[event.key]();
    }
  });
});
