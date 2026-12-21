// Render the repo's markdown docs into the GitHub Pages site.
// Usage: bronze run .github/scripts/build_site.js -- [outDir]

const REPO = 'https://github.com/wlejon/brotensor';
const BLOB = `${REPO}/blob/main`;

// Every page we render, in nav order. Entry: [stem, srcPath, label].
const PAGES = [
  ['index', 'README.md', 'Home'],
  ['architecture', 'docs/architecture.md', 'Architecture'],
  ['api', 'docs/api.md', 'API'],
  ['op-coverage', 'docs/op-coverage.md', 'Op coverage'],
  ['vulkan', 'docs/vulkan.md', 'Vulkan'],
  ['testing', 'docs/testing.md', 'Testing'],
];
const STEMS = new Set(PAGES.map(([stem]) => stem));

const CSS = `
:root { color-scheme: light dark; --fg:#1f2328; --bg:#fff; --muted:#59636e;
        --line:#d1d9e0; --link:#0969da; --code-bg:#f6f8fa; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e6edf3; --bg:#0d1117; --muted:#9198a1;
          --line:#3d444d; --link:#4493f8; --code-bg:#151b23; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); line-height:1.6;
       font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; }
nav { border-bottom:1px solid var(--line); padding:1rem 1.5rem; display:flex;
      flex-wrap:wrap; gap:1.25rem; align-items:baseline; }
nav .brand { font-weight:700; letter-spacing:-.01em; }
nav a { color:var(--link); text-decoration:none; }
nav a:hover { text-decoration:underline; }
nav .spacer { flex:1; }
main { max-width:56rem; margin:0 auto; padding:2rem 1.5rem 5rem; }
main a { color:var(--link); }
h1,h2,h3 { line-height:1.25; margin-top:2rem; }
h1 { letter-spacing:-.02em; }
h2 { border-bottom:1px solid var(--line); padding-bottom:.3rem; }
code { background:var(--code-bg); padding:.15em .35em; border-radius:6px;
       font-size:.9em; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
pre { background:var(--code-bg); padding:1rem; border-radius:8px; overflow-x:auto; }
pre code { background:none; padding:0; }
/* Wide tables scroll inside themselves rather than pushing the page sideways
   (op-coverage.md has wide tables). */
.table-wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; }
th,td { border:1px solid var(--line); padding:.4rem .7rem; text-align:left; }
th { background:var(--code-bg); }
blockquote { margin:0; padding-left:1rem; border-left:3px solid var(--line); color:var(--muted); }
img { max-width:100%; }
footer { border-top:1px solid var(--line); margin-top:3rem; padding-top:1rem;
         color:var(--muted); font-size:.9em; }
`;

const escHtml = (s) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function rewriteLink(href) {
  if (/^(?:[a-z][a-z0-9+.-]*:|\/\/|#)/i.test(href)) return href;
  const m = /^(?:\.\.?\/)*(?:docs\/)?([\w.-]+)\.md(#.*)?$/.exec(href);
  if (m && STEMS.has(m[1])) return m[1] + '.html' + (m[2] || '');
  return `${BLOB}/${href.replace(/^(?:\.\.?\/)+/, '')}`;
}

function slugify(raw, seenIds) {
  const base = raw
    .replace(/`([^`]*)`/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[*_~]/g, '')
    .toLowerCase()
    .replace(/[^\w\s-]/g, '')
    .trim()
    .replace(/[\s_-]+/g, '-') || 'section';
  const count = seenIds.get(base) || 0;
  seenIds.set(base, count + 1);
  return count === 0 ? base : `${base}-${count}`;
}

function formatEmphasis(s) {
  return s
    .replace(/\*\*\*([^*]+)\*\*\*/g, '<strong><em>$1</em></strong>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/__([^_]+)__/g, '<strong>$1</strong>')
    .replace(/\*([^*\n]+)\*/g, '<em>$1</em>')
    .replace(/(^|[^\w])_([^_\n]+)_(?=[^\w]|$)/g, '$1<em>$2</em>');
}

function renderInline(raw) {
  const tokens = [];
  const stash = (html) => `\x00T${tokens.push(html) - 1}\x00`;

  let s = raw.replace(/(`+)([\s\S]*?)\1/g, (_, _ticks, code) => {
    const trimmed = code.length >= 2 && code.startsWith(' ') && code.endsWith(' ')
      ? code.slice(1, -1) : code;
    return stash(`<code>${escHtml(trimmed)}</code>`);
  });

  s = s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  s = s.replace(/\[!\[([^\]]*)\]\(([^)\s]+)\)\]\(([^)\s]+)\)/g, (_, alt, img, href) =>
    stash(`<a href="${escHtml(rewriteLink(href))}"><img alt="${escHtml(alt)}" src="${escHtml(rewriteLink(img))}"></a>`));
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, img) =>
    stash(`<img alt="${escHtml(alt)}" src="${escHtml(rewriteLink(img))}">`));
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, href) =>
    stash(`<a href="${escHtml(rewriteLink(href))}">${formatEmphasis(label)}</a>`));

  s = formatEmphasis(s);
  for (let pass = 0; pass < 3 && s.includes('\x00T'); pass++) {
    s = s.replace(/\x00T(\d+)\x00/g, (_, idx) => tokens[Number(idx)]);
  }
  return s;
}

function splitTableRow(line) {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  const cells = [];
  let cur = '';
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '\\' && s[i + 1] === '|') { cur += '|'; i++; }
    else if (s[i] === '|') { cells.push(cur.trim()); cur = ''; }
    else cur += s[i];
  }
  cells.push(cur.trim());
  return cells;
}

const TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$/;
const LIST_ITEM_RE = /^(\s*)(?:([-*+])|(\d+)\.)\s+(.*)$/;
const HEADING_RE = /^(#{1,6})\s+(.*)$/;
const FENCE_RE = /^(\s*)(`{3,}|~{3,})\s*([^\s`~]*)?.*$/;
const HR_RE = /^\s*(?:[-*_]\s*){3,}$/;

function isBlockStart(lines, i) {
  const line = lines[i];
  return !line.trim() || FENCE_RE.test(line) || HEADING_RE.test(line) || HR_RE.test(line) ||
    /^\s*>\s?/.test(line) || LIST_ITEM_RE.test(line) ||
    (line.includes('|') && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1]));
}

function renderMarkdown(md, seenIds = new Map()) {
  const lines = md.replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    const fm = FENCE_RE.exec(line);
    if (fm) {
      const closeRe = new RegExp(`^\\s*${fm[2][0]}{${fm[2].length},}\\s*$`);
      const codeLines = [];
      for (i++; i < lines.length && !closeRe.test(lines[i]); i++) codeLines.push(lines[i]);
      if (i < lines.length) i++;
      const cls = fm[3] ? ` class="language-${escHtml(fm[3])}"` : '';
      out.push(`<pre><code${cls}>${escHtml(codeLines.join('\n'))}\n</code></pre>`);
      continue;
    }

    const hm = HEADING_RE.exec(line);
    if (hm) {
      const lvl = hm[1].length;
      const text = hm[2].replace(/\s+#+\s*$/, '').trim();
      out.push(`<h${lvl} id="${escHtml(slugify(text, seenIds))}">${renderInline(text)}</h${lvl}>`);
      i++;
      continue;
    }

    if (HR_RE.test(line)) { out.push('<hr>'); i++; continue; }

    if (/^\s*>\s?/.test(line)) {
      const qLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) qLines.push(lines[i++].replace(/^\s*>\s?/, ''));
      out.push(`<blockquote>\n${renderMarkdown(qLines.join('\n'), seenIds)}\n</blockquote>`);
      continue;
    }

    if (line.includes('|') && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1])) {
      const headers = splitTableRow(line);
      const aligns = splitTableRow(lines[i + 1]).map((c) =>
        c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : '');
      const rows = [];
      for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes('|'); i++) {
        rows.push(splitTableRow(lines[i]));
      }
      const attr = (k) => (aligns[k] ? ` style="text-align:${aligns[k]}"` : '');
      const thead = '<thead><tr>' + headers.map((h, k) => `<th${attr(k)}>${renderInline(h)}</th>`).join('') + '</tr></thead>';
      const tbody = '<tbody>' + rows.map((r) => '<tr>' +
        headers.map((_, k) => `<td${attr(k)}>${renderInline(r[k] ?? '')}</td>`).join('') + '</tr>').join('\n') + '</tbody>';
      out.push(`<div class="table-wrap"><table>\n${thead}\n${tbody}\n</table></div>`);
      continue;
    }

    if (LIST_ITEM_RE.test(line)) {
      const stack = [];
      const buf = [];
      while (i < lines.length) {
        const lm = LIST_ITEM_RE.exec(lines[i]);
        if (!lm) break;
        const indent = lm[1].length;
        const tag = lm[2] ? 'ul' : 'ol';
        const content = [lm[4]];
        for (i++; i < lines.length && lines[i].trim() && !isBlockStart(lines, i); i++) content.push(lines[i].trim());
        while (stack.length > 0 && indent < stack[stack.length - 1].indent) buf.push(`</li></${stack.pop().tag}>`);
        if (stack.length === 0 || indent > stack[stack.length - 1].indent) {
          stack.push({ indent, tag });
          buf.push(`<${tag}><li>${renderInline(content.join(' '))}`);
        } else if (stack[stack.length - 1].tag !== tag) {
          buf.push(`</li></${stack.pop().tag}><${tag}><li>${renderInline(content.join(' '))}`);
          stack.push({ indent, tag });
        } else {
          buf.push(`</li><li>${renderInline(content.join(' '))}`);
        }
        if (i < lines.length && !lines[i].trim() && i + 1 < lines.length && LIST_ITEM_RE.test(lines[i + 1])) i++;
      }
      while (stack.length > 0) buf.push(`</li></${stack.pop().tag}>`);
      out.push(buf.join('\n'));
      continue;
    }

    const pLines = [line];
    for (i++; i < lines.length && !isBlockStart(lines, i); i++) pLines.push(lines[i]);
    out.push(`<p>${renderInline(pLines.join('\n'))}</p>`);
  }
  return out.join('\n');
}

function renderPage(title, nav, body) {
  return `<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escHtml(title)}</title>
<style>${CSS}</style>
<nav>
  <span class="brand">brotensor</span>
  ${nav}
  <span class="spacer"></span>
  <a href="${REPO}">GitHub</a>
</nav>
<main>
${body}
<footer>Built from <a href="${BLOB}">the repository</a>.</footer>
</main>
`;
}

function main() {
  const outDir = Bronze.args[0] || 'site';
  Bronze.fs.mkdir(outDir);
  const restNav = PAGES.slice(1).map(([stem, , label]) => `<a href="${stem}.html">${label}</a>`).join(' ');
  const nav = `<a href="index.html">Home</a> ${restNav} <a href="coverage/index.html">Coverage</a>`;

  for (const [stem, src, label] of PAGES) {
    if (!Bronze.fs.exists(src)) {
      console.error(`build_site: missing ${src}`);
      Bronze.exit(1);
    }
    const body = renderMarkdown(Bronze.fs.readText(src));
    const title = stem === 'index' ? 'brotensor' : `brotensor: ${label}`;
    const outPath = Bronze.path.join(outDir, `${stem}.html`);
    Bronze.fs.writeText(outPath, renderPage(title, nav, body));
    console.log(`build_site: ${src} -> ${outPath}`);
  }
}

main();
