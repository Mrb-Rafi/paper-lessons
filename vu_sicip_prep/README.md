# VU-SICIP Admission Test Prep — Interactive Web Book

A short, beginner-friendly guide (no networking background assumed) for the MCQ admission test of the **VU-SICIP Vendor Certification Training Project** (Varendra University, Network Administration / Cisco CCNA track). Live: https://mrb-rafi.github.io/paper-lessons/vu_sicip_prep/ · PDF (34 pages, also linked from the web book): [`VU-SICIP-Admission-Prep.pdf`](VU-SICIP-Admission-Prep.pdf)

## What's inside

11 short chapters in 4 parts, 12 widgets, 90 exam-style MCQs with explanations, and a timed mock test (25 or 50 questions, optional negative marking, per-chapter score).

| Part | Chapters |
|---|---|
| I · Fundamentals | What is a network? · The layers: OSI and TCP/IP · Cables, Wi-Fi and signals · Ethernet and switches |
| II · IP addressing and routing | IP addresses and binary · Subnetting, step by step · Routing and IPv6 basics |
| III · Services and security | TCP, UDP and port numbers · Everyday network services · Security basics |
| IV · Practice | Timed mock test, cheat sheet, word list, sources |

Every term is explained the first time it appears, with “In plain words” boxes using everyday comparisons. Theory that is asked less often (Nyquist/Shannon, line coding, CRC, parity, CSMA) is kept as short plain-language tables inside Chapters 3 and 4.

## What is known about the test

Only that selection is by an MCQ admission test plus an interview (official site), and that the Network Administration course prepares for Cisco CCNA. No syllabus or past paper is published, so the topic focus is an estimate. All questions were written for this book.

## Building

The book is written in `src/*.html`. The web page and the PDF are built from the same source:

```
python build.py          # assemble index.html
python build.py --pdf    # + print VU-SICIP-Admission-Prep.pdf via headless Chrome/Edge
```

`index.html?print` is the print layout: compact type, the subnet calculator printed as a worked example, other widgets hidden, and each chapter's quiz turned into numbered MCQs with an answer key.

## Layout

```
src/                     the source, one HTML file per part
index.html               built book (do not edit by hand)
build.py                 builder (+ PDF)
assets/css/book.css      engine styles (accent colour changed)
assets/css/prep.css      this book's extra styles + print styles
assets/js/core.js        engine (window.Book)
assets/js/widgets-*.js   widgets: net (Part I + shared helpers), ip (Part II), practice (ports, mock test)
assets/js/print.js       print/PDF mode
assets/img/cover.svg     catalogue card
```

An independent study aid, not an official publication of Varendra University or SICIP.
