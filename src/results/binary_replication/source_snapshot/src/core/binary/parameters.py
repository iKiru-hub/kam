# Starting values, not fitted parameters.
network_parameters = dict(
    ecin_size=100,
    ca3_size=100,
    ca1_size=100,
    ca3_ecin_size=20,  # K_ECin: distinct randomly sampled inputs per CA3 neuron.
    ca3_k=10,
    ca1_k=10,
    ca1_activation='smooth',
    ca1_biological='binary',
    ca3_activation='binary',
    ca3_beta=100.,
    ca1_beta=40.,
    is_beta=25.,
    ecout_beta=25.,
    ca1_ca3_lmbda=.8,
    ca1_ca3_p=0.,
)
