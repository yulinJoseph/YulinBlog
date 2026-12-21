# YulinBlog

Entrance: https://yulinjoseph.github.io/YulinBlog

Theme: [PaperMod](https://github.com/adityatelange/hugo-PaperMod)

## Markdown slides

Add `slides: true` to a post's front matter. Separate slides with a line containing
`---`, with a blank line on either side. Hugo renders the Markdown, and the local
[Reveal.js](https://revealjs.com/) player uses the resulting top-level horizontal
rules as slide breaks. Code blocks and quoted rules stay inside their slide.

```markdown
---
title: "Course notes"
slides: true
---

# Introduction

Opening remarks

---

# Results

![Experiment](results.png)
```

Use **Present** or **F** for fullscreen and **Esc** to exit. Move with the arrow
keys, swipe horizontally, or select a page number. **Article** shows the full
post. Link directly to a slide with `#slide-3` or to the text with `#article`.

See [Academic Paper Writing](content/courses/AcademicPaperWriting.md) for an example.

## Math in articles and slides

Hugo renders formulas at build time. Use `$x_i$` or `\(x_i\)` for inline math.
Write subscripts with `_` directly. For display math, put `$$` on separate
lines and leave a blank line before and after the block. The delimiters
`\[` and `\]` also work.

```markdown
The samples are $x_1, \dots, x_n$.

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i
$$
```

When upgrading Hugo, check the KaTeX version in `hugo env`. If it changes,
update the matching CSS, fonts and license in `static/vendor/katex/` and
the stylesheet path in `layouts/partials/extend_head.html`.
