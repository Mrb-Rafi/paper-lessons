# VU-SICIP Admission Test Prep — Interactive Web Book

A short, high-yield guide for the MCQ admission test of the **VU-SICIP Vendor Certification Training Project** (Varendra University, Network Administration / Cisco CCNA track). Live: https://mrb-rafi.github.io/paper-lessons/vu_sicip_prep/ · PDF (27 pages): [`VU-SICIP-Admission-Prep.pdf`](VU-SICIP-Admission-Prep.pdf)

## What's inside

11 short chapters in 4 parts, 12 widgets, 95 exam-style MCQs with explanations, and a timed mock test (25 or 50 questions, optional negative marking, per-chapter score).

| Part | Chapters |
|---|---|
| I · Fundamentals | Networks, devices and domains · OSI and TCP/IP · Cabling, media and signal basics · Ethernet, switching and VLANs |
| II · IP addressing and routing | IPv4 addresses · Subnetting and VLSM · Routing and IPv6 essentials |
| III · Transport, services and security | TCP, UDP and ports · DNS, DHCP, ARP, ICMP and NAT · Security essentials |
| IV · Practice | Timed mock test, cheat sheet, sources |

Theory that is asked less often (Nyquist/Shannon, line coding, CRC, Hamming, ALOHA, CSMA) is kept as one-line quick facts inside Chapters 3 and 4.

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
