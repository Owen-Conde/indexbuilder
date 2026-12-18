from indexbuilder import Index, YahooProvider, compare

yahoo = YahooProvider()
sp500 = Index.sp500(yahoo).named("S&P 500 (equal weight)")
no_ai = sp500.exclude(theme="AI").named("S&P 500 without AI")





print(no_ai.explain())
print(no_ai.members().head(10))

result = compare({"S&P 500": sp500, "No AI": no_ai}, start="2019-01-01")
print(result.stats.round(3))
for w in result.warnings:
    print("Note:", w)
