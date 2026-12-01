"""French + English stop words for the BM25 tokenizer (P1-T19). Data, not thresholds.

Folded form (lowercase, no accents), as produced by bm25.tokenize before the stop-word filter.
"""

FRENCH = """
a ai aie aient aies ait alors as au aucun aucune aupres auquel aura aurai auraient aurais aurait auras aurez auriez
aurions aurons auront aussi autre autres aux auxquelles auxquels avaient avais avait avant avec avez aviez avions avoir
avons ayant ayez ayons c ca car ce ceci cela celle celles celui cependant ces cet cette ceux chacun chacune chaque chez
ci comme comment d dans de des desquelles desquels deux dont du duquel elle elles en encore entre es est et etaient
etais etait etant ete etes etiez etions etre eu eue eues eumes eurent eus eusse eussent eusses eussiez eussions eut
eutes eux fait faites fois font furent fus fusse fussent fusses fussiez fussions fut futes ici il ils j je jusqu
jusque l la laquelle le lequel les lesquelles lesquels leur leurs lors lorsque lui m ma mais me meme memes mes moi mon
n ne ni non nos notre nous on ont ou par parce pas peu peut plus pour pourquoi qu quand que quel quelle quelles quels
qui quoi s sa sans se sera serai seraient serais serait seras serez seriez serions serons seront ses si sien sienne
siens soi soient sois soit sommes son sont soyez soyons suis sur t ta te tes toi ton tous tout toute toutes tres tu un
une unes uns vos votre vous y
"""

ENGLISH = """
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves
"""

STOP_WORDS: frozenset[str] = frozenset(FRENCH.split()) | frozenset(ENGLISH.split())
