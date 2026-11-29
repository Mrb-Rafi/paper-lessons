# VU-SICIP Admission Test Prep — Interactive Web Book

Preparation for the MCQ admission test of the **VU-SICIP Vendor Certification Training Project** (Varendra University, Network Administration / Cisco CCNA track). Live: https://mrb-rafi.github.io/paper-lessons/vu_sicip_prep/ · PDF: [`VU-SICIP-Admission-Prep.pdf`](VU-SICIP-Admission-Prep.pdf)

## What's inside

20 chapters in 6 parts, 23 widgets, 228 exam-style MCQs with explanations, and a timed mock test (25/50/100 questions, optional negative marking, per-chapter score).

| Part | Chapters |
|---|---|
| I · Network foundations | Networks, topologies, devices · OSI and TCP/IP · Data, signals, Nyquist/Shannon · Line coding, modulation, multiplexing · Media and cabling |
| II · Data link and LANs | Error detection (parity, CRC, checksum, Hamming) · Multiple access (ALOHA, CSMA/CD, CSMA/CA) · Ethernet, switching, VLANs, STP |
| III · The network layer | IPv4 and binary · Subnetting · VLSM and summarisation · IPv6 · Routing and routing protocols |
| IV · Transport, services, security | TCP/UDP and ports · DNS, DHCP, NAT, ARP, ICMP · Network security and ACLs · Wireless, Cisco IOS, automation |
| V · Beyond networking | Computer fundamentals · Aptitude and English |
| VI · Practice | Timed mock test, cheat sheet, glossary, sources |

## What is known about the test

Only that selection is by an MCQ admission test plus an interview (official site), and that the Network Administration course prepares for Cisco CCNA. No syllabus or past paper is published, so the topic weighting in the front matter is an estimate based on the CCNA 200-301 topics, the standard undergraduate networking syllabus, and comparable Bangladeshi ICT admission tests. All questions were written for this book.

## Building

The book is written in `src/*.html` (one file per part). The web page and the PDF are built from the same source:

```
python build.py          # assemble index.html
python build.py --pdf    # + print VU-SICIP-Admission-Prep.pdf via headless Chrome/Edge
```

`index.html?print` is the print layout: static widgets show their worked example, drills point to the web book, each chapter's quiz becomes numbered MCQs with an answer key, and the mock chapter gets a fixed 50-question paper.

## Layout

```
src/                     the source, one HTML file per part
index.html               built book (do not edit by hand)
build.py                 builder (+ PDF)
assets/css/book.css      engine styles (accent colour changed)
assets/css/prep.css      this book's extra styles + print styles
assets/js/core.js        engine (window.Book)
assets/js/widgets-*.js   widgets: net (Parts I–II), ip (Part III), practice (Parts IV–VI)
assets/js/print.js       print/PDF mode
assets/img/cover.svg     catalogue card
```

An independent study aid, not an official publication of Varendra University or SICIP.
