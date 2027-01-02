# Real studies

Does bstats reach the published results of real studies? Twelve studies, done on 2027-01-02 with 0.12.1 and the fixes after it. The published
numbers are in `published.md`, which was written before bstats saw the data. `ref.R` and `red.R` are the same analyses in R.
The data is not here: some of it has no stated terms.

"Same" means the same result to the digits that were published, or a difference that the data explains. `ref.R` agrees with
bstats on every number that both give. The adjusted blood storage model was not repeated in R.

| Study | Published | bstats | Verdict |
|---|---|---|---|
| Aspirin after a stroke, 19,435 patients (Lancet 1997) | Dead or dependent 62.2% against 63.5%, p = 0.07. Adjusted p = 0.03 | 62.2% against 63.5%, p = 0.072. Adjusted p = 0.032 | Same, after joining two outcomes outside bstats |
| Indomethacin against pancreatitis, 602 (NEJM 2012) | 9.2% against 16.9%, p = 0.005 | 9.2% against 16.9%, p = 0.0047 | Same |
| Periodontal treatment and preterm birth, 823 (NEJM 2006) | Hazard ratio 0.93 (0.63 to 1.37), p = 0.70 | 0.929 (0.630 to 1.368), p = 0.71 | Same. The data has one more birth in each group |
| Licorice gargle, 235 (Anesth Analg 2013) | Sore throat 19 against 36%, 10 against 35%, 21 against 45%. Risk ratios 0.54, 0.31, 0.48 | The same percentages | Percentages the same. No risk ratios in bstats. R gives 0.52, 0.29, 0.46 without the paper's adjustment |
| Sulindac and polyps, 22 (NEJM 1993) | Fewer polyps, p = 0.014 at 9 months | Fewer, p = 0.0038 at 12 months | Same direction. The data has no 9 months |
| Nerve block, 103 (RAPM 2011) | Sensory onset not different, motor onset faster when combined | p = 0.067 and p = 0.032 | Same |
| Two laryngoscopes, 99 of 105 (Anesth Analg 2011) | Median 26 against 38 seconds. First attempt 92% against 86% | 26 against 38.1. 91.8% against 86% | Same. Showed two notes that contradicted each other |
| Blood storage and cancer, 316 of 405 (Mayo 2011) | Free of recurrence after 5 years 74, 71, 76%. Adjusted p = 0.82 | 75.1, 71.3, 75.8%. Adjusted p = 0.75 | Same conclusion. The data has fewer patients, and the paper's columns aren't listed |
| Botulinum toxin, 109 (Neurology 1999) | Improvement 4.3, 9.3 and 11.7 | 4.4, 9.1 and 12.0 | Same, and showed that the codebook has the groups the wrong way around |
| Virus after a transplant, 64 (Exp Clin Transplant 2011) | 19% against 48%, p = 0.029 | 18.8% against 47.9% | Percentages the same. The p-value is a log-rank test, 0.0288 in R. bstats can't split a number at a cutoff into groups |
| Neck pain in virtual reality, 24 (Psych Sci 2015) | Pain at 7% less and 6% more rotation | 6.9% less, 6.5% more | Same. Showed that `repeated` didn't warn of two rows for each person |
| Red cards and skin tone, 146,028 pairs (AMPPS 2018) | 29 teams: odds ratios 0.89 to 2.93, median 1.31 | 1.34, or 1.40 with players as subjects, and 1.36 with positions and leagues too | Inside the range. Players and referees together isn't possible |

The table is from before the gaps below were closed.

## Fixed

1. `proportion` said to go by the p-value, and in another note that it is rough. Now it points to Fisher's exact test when groups have few rows.
2. `paired` and `repeated` with a column for each time didn't notice several rows for each person.
3. `fit --subject patient` warned about repeated numbers in `id`, when the patients were told apart already.
4. **Wrong without a warning:** `--subject site --subject id` when numbers start again at every site. Patient 1 of every site was taken to be the
   same one, and in the botulinum trial intervals were less than half as wide as they should be. Now a note says so, and `--subject site,id` takes both together.
5. Several values couldn't count as yes, nor a limit, and a number couldn't be split into groups. Now a condition can take the place of a column. This gives
   the figures of the stroke trial (`--value "OCCODE=1 or OCCODE=2" --is yes`, without the rows where `OCCODE` is 0 or 9), of the virus
   after a transplant (`survival --by "aKIRs>=5"`, log-rank p = 0.029) and of the licorice gargle (`--value "pacu30min_throatPain>0" --is yes`), straight from the files.
6. No risk ratios. Now `proportion --by` gives them: 0.52 (0.33 to 0.80) for the licorice gargle 30 minutes after waking up, where the paper has 0.54 after adjustment.

## Not fixed

1. No risk ratios that are adjusted for other columns. `fit --difference` has the difference in percentage points.
2. With `--is`, `--of` or `--counts` there can be only one `--subject`.
3. Mixed models for yes or no are slow on many rows: the red cards (124,621 rows, 1,585 players) take
   82 seconds with skin alone, and R 17. With positions and leagues R needs 512 to 529 seconds, and bstats 270 on a busy computer.
4. Files that aren't UTF-8 have to be converted first. The error says how, and that works.
