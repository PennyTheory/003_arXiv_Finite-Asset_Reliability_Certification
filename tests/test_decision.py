from farc_r5.decision import controlled_cost_evaluation


def test_controlled_cost_policy_executes_or_refuses_by_cell():
    cells, assets = controlled_cost_evaluation(evaluation_units=80)
    assert len(cells) == 64
    assert len(assets) == 64 * 80
    refused = cells.loc[~cells.policy_active]
    assert (refused.evaluation_accepted_units == 0).all()
    assert (refused.policy_mean_cost == refused.comparator_mean_cost).all()
