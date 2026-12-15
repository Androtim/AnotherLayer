# Accessibility Statement

ReXS / **XBuild** and the public progress tracker at `https://progress.minixs.dev/` are designed to be readable and usable across desktop, mobile, and assistive technologies.

## Current Accessibility Practices
- **Color Contrast & Theme Choice:** The progress tracker defaults to a high-contrast light theme with an optional dark mode toggle saved locally in the browser (`rexs-theme`).
- **Keyboard Navigation & Semantics:** Navigation tabs, expandable developer detail panels (`<details>`), and the legal/contact modal support keyboard focus and semantic landmarks (`<header>`, `<main>`, `<nav>`, `<footer>`, `aria-label`, `role="dialog"`).
- **Responsive Layout:** Verified at desktop (`1440px`) and mobile (`390px`) widths with zero horizontal scrolling.
- **Plain-English Documentation:** Both the website and [`docs/ENGINEERING_NOTEBOOK.pdf`](./docs/ENGINEERING_NOTEBOOK.pdf) pair low-level technical details with plain-English explanations and vector diagrams.

## Reporting Accessibility Barriers
If you encounter an accessibility issue on `https://progress.minixs.dev/`, in our documentation, or in our tooling, please open an issue on GitHub or email **contact@minixs.dev** so we can fix it promptly.
