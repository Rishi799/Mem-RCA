# Reference audit for the revised paper

**Scope:** `deliverables/paper_v2/refs.bib`, 44 entries, checked on 2026-11-24.

**Method:**
- Entries with a DOI were looked up on the Crossref REST API (`api.crossref.org/works/<doi>`). Title, authors, venue, year, volume, issue and pages were compared with the bib entry.
- Conference papers without a DOI (ICLR, ICML, NeurIPS before 2022, JMLR) were checked against their arXiv abstract page: title, authors and date.
- Entries were corrected where they differed. Three DOIs in the first draft's candidate list were wrong and were replaced after a title search:

| Paper | Wrong DOI | Correct DOI |
|---|---|---|
| Eadro | `…00157` | `10.1109/ICSE48619.2023.00150` |
| Soldani and Brogi survey | `10.1016/j.jss.2021.111061` | `10.1145/3501297` |
| RUN | `10.1609/aaai.v38i1.27794` | `10.1609/aaai.v38i1.27772` |

## Result

| Key | Checked against | Status |
|---|---|---|
| hochreiter1997lstm | Crossref 10.1162/neco.1997.9.8.1735 | verified |
| velickovic2018gat | arXiv:1710.10903 | verified (ICLR 2018) |
| scheirer2013osr | Crossref 10.1109/TPAMI.2012.256 | verified |
| bendale2016openmax | Crossref 10.1109/CVPR.2016.173 | verified |
| geng2021osrsurvey | Crossref 10.1109/TPAMI.2020.2981604 | verified |
| yang2024oodsurvey | Crossref 10.1007/s11263-024-02117-4 | verified |
| dhamija2018agnostophobia | arXiv:1811.04110 | verified |
| hendrycks2017msp | arXiv:1610.02136 | verified |
| lee2018mahalanobis | arXiv:1807.03888 | verified |
| liu2020energy | arXiv:2010.03759 | verified |
| sun2022knnood | arXiv:2204.06507 | verified |
| vaze2022osr | arXiv:2110.06207 | verified (arXiv title ends with "?") |
| liu2008iforest | Crossref 10.1109/ICDM.2008.17 | verified |
| breunig2000lof | Crossref 10.1145/342009.335388 | verified |
| ledoit2004shrinkage | Crossref 10.1016/S0047-259X(03)00096-4 | verified |
| snell2017proto | arXiv:1703.05175 | verified |
| rebuffi2017icarl | Crossref 10.1109/CVPR.2017.587 | verified |
| campello2013hdbscan | Crossref 10.1007/978-3-642-37456-2_14 | verified |
| wu2020microrca | Crossref 10.1109/NOMS47738.2020.9110353 | verified |
| yu2021microrank | Crossref 10.1145/3442381.3449905 | verified |
| li2021tracerca | Crossref 10.1109/IWQOS52092.2021.9521340 | verified, 15 authors |
| li2022circa | Crossref 10.1145/3534678.3539041 | verified |
| ikram2022rcd | Crossref 10.52202/068431-2259 | verified |
| lin2024run | Crossref 10.1609/aaai.v38i1.27772 | verified (DOI corrected) |
| pham2024baro | Crossref 10.1145/3660805 | verified |
| pham2025rcaeval | Crossref 10.1145/3701716.3715290 | verified, WWW '25 Companion |
| lee2023eadro | Crossref 10.1109/ICSE48619.2023.00150 | verified (DOI corrected) |
| yu2023nezha | Crossref 10.1145/3611643.3616249 | verified |
| zhang2023diagfusion | Crossref 10.1109/TSC.2023.3290018 | verified, 13 authors |
| wang2025trafaultdia | Crossref 10.1145/3715742 | verified, PACMSE 2(FSE) |
| ahmed2023llmrca | Crossref 10.1109/ICSE48619.2023.00149 | verified |
| chen2024rcacopilot | Crossref 10.1145/3627703.3629553 | verified, 18 authors |
| wang2024rcagent | Crossref 10.1145/3627673.3680016 | verified |
| soldani2022survey | Crossref 10.1145/3501297 | verified (DOI corrected) |
| zhang2025survey | Crossref 10.1145/3715005 | verified, TOSEM 35(1) |
| zhou2021trainticket | Crossref 10.1109/TSE.2018.2887384 | verified |
| buljic2026graph | arXiv:2609.27069 | verified; **preprint**, not peer reviewed |
| gensheimer2019survival | Crossref 10.7717/peerj.6257 | verified |
| harrell1982cindex | Crossref 10.1001/jama.1982.03320430047030 | verified; Crossref lists only the first author, so the entry uses "and others" |
| mann1947test | Crossref 10.1214/aoms/1177730491 | verified |
| guo2017calibration | arXiv:1706.04599 | verified |
| loshchilov2019adamw | arXiv:1711.05101 | verified |
| paszke2019pytorch | arXiv:1912.01703 | verified |
| pedregosa2011sklearn | arXiv:1201.0490 | verified; JMLR volume and pages from the journal's citation |

## Not verified

- **Page ranges of the ICLR, ICML and NeurIPS papers** (where present) were not checked, and venue names come from the arXiv comments, not from the proceedings.
- **The literature search** was a Crossref keyword search, not a systematic review. The paper says so in Section V.

## Plagiarism and AI detection

- **No similarity checker** (iThenticate, Turnitin) and **no AI-detection tool** was run. No similarity percentage is claimed.
- **Origin of the text:** the manuscript was written from scratch from the project's own results and code. It does not reuse text from the cited papers.
- **AI-use disclosure:** the use of an AI assistant is disclosed in the Acknowledgment.
- **Before submission:** run the venue's CrossCheck (iThenticate) check.
