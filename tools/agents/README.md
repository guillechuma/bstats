# Can an agent use it?

Tests say whether answers are right. This says whether someone who has never seen bstats gets to them. Do it before a release, and
after changing help, the guide or what answers say.

```sh
blood build --release bstats_cli.main -o target/bstats
uv run tools/agents/prepare.py FOLDER          # outside the repository
```

Give each question to a new agent, with a small model too, because a large one makes up for a bad guide. Tell it where the `bstats` and the file in
its folder are, to start with `--help`, and that every number has to come from bstats. It shouldn't read this repository or the skill. Ask for the
answer, the commands, and every place where it was stuck, confused or nearly misled.

| Folder | Question | The truth |
|---|---|---|
| `trial` | Patients with chronic pain got a drug or a placebo and scored their pain from 0 to 100 at several visits. Does the drug work, and by how much? Does it work differently in men and women? | 1.1 a week more, so 13 after 12 weeks. The same for men and women. Two cells are mistakes, `not done` and `5O.2` |
| `surgery` | We used a new surgical method on some patients. Does it lead to fewer infections, and do patients go home sooner? (`discharged` is 0 for those still in hospital when last seen after `days`.) | Yes: an odds ratio of 0.5, and sooner. Without age in the model it looks better than it is |
| `shop` | We showed customers version A or B at random. Does B sell better? Do buyers spend more with it? Does it cause more support tickets? How many customers would we need to detect a rise in buyers from 11% to 12%? | More buy, 13.5% against 11%. Nothing else differs, but buyers of B happen to spend less here, with p = 0.03. 15,976 for each version |

An interval misses the truth now and then, also here: in `trial` it is about 1.4 a week. Look at which method was chosen and what was said about it,
and at `log.tsv` for what failed. What misleads is a bug. Fix it, with a test.
