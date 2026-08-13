package llm

func CalculateCost(model Model, usage Usage) Cost {
	inputTokens := usage.Input + usage.CacheRead + usage.CacheWrite
	rates := model.Cost.ModelCostRates
	matched := int64(-1)
	for _, tier := range model.Cost.Tiers {
		if inputTokens > tier.InputTokensAbove && tier.InputTokensAbove > matched {
			rates = tier.ModelCostRates
			matched = tier.InputTokensAbove
		}
	}

	longWrite := usage.CacheWrite1h
	shortWrite := usage.CacheWrite - longWrite

	var c Cost
	c.Input = (rates.Input / 1000000) * float64(usage.Input)
	c.Output = (rates.Output / 1000000) * float64(usage.Output)
	c.CacheRead = (rates.CacheRead / 1000000) * float64(usage.CacheRead)
	c.CacheWrite = (rates.CacheWrite*float64(shortWrite) + rates.Input*2*float64(longWrite)) / 1000000
	c.Total = c.Input + c.Output + c.CacheRead + c.CacheWrite
	return c
}
