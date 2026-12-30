import pastas as ps


def get_model(head,
              prec,
              evap,
              river=None,
              recharge=ps.rch.Linear,
              recharge_kwargs=None,
              rfunc=ps.Gamma,
              stressmodel_rfunc=ps.Gamma,
              stressmodel_settings="waterlevel",
              name=None,
              settings=None,
              set_parameters=True,
              solve=True):
    ml = ps.Model(head, name=name)

    if recharge_kwargs is None:
        recharge_kwargs = {}

    ps.RechargeModel(
        ml,
        prec,
        evap,
        name="rch",
        recharge=recharge(**recharge_kwargs),
        rfunc=rfunc(),
    )

    if river is not None:
        sm_kwargs = {}
        if stressmodel_settings is not None:
            sm_kwargs["settings"] = stressmodel_settings
        ps.StressModel(
            ml, river, name="getij", rfunc=stressmodel_rfunc(), **sm_kwargs
        )

    if solve:
        ml = solve_model(ml, settings=settings, set_parameters=set_parameters)

    return ml


def solve_model(ml, settings, set_parameters=True):
    if set_parameters:
        if "getij" in ml.stressmodels.keys():
            ml.set_parameter("getij_a", pmax=50)
            # if "getij_n" in ml.parameters.index:
            #     ml.set_parameter("getij_n", pmin=1)
            ml.set_parameter("getij_A", initial=0.5, pmin=0, pmax=1)

        ml.set_parameter("rch_a", pmax=500)
        if "rch_n" in ml.parameters.index:
            ml.set_parameter("rch_n", pmin=1)
        ml.set_parameter("rch_A", pmax=2)

        if "rch_gamma" in ml.parameters.index:
            ml.set_parameter("rch_gamma", pmin=1, pmax=3)
            ml.set_parameter("rch_kv", pmin=0.5, pmax=1.5)

    # Solve the model
    ml.solve(**settings)

    ps.ArNoiseModel(ml)

    if "rch_srmax" in ml.parameters.index and set_parameters:
        ml.set_parameter("rch_srmax", vary=False)

    ml.solve(**settings, initial=False)
    return ml
