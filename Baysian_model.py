# Install pgmpy if not already installed:
# !pip install pgmpy

from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# 1. Define the Network Structure
# Nodes: Smoking (S), Lung Cancer (C), Bronchitis (B), 
# Tuberculosis (T), Dyspnea (D), X-Ray (X)
medical_model = BayesianNetwork([
    ('Smoking', 'Lung Cancer'),
    ('Smoking', 'Bronchitis'),
    ('Tuberculosis', 'X-Ray'),
    ('Lung Cancer', 'X-Ray'),
    ('Lung Cancer', 'Dyspnea'),
    ('Bronchitis', 'Dyspnea')
])

# 2. Define Conditional Probability Tables (CPTs)

# Smoking (S): 20% of the population smokes
cpd_smoking = TabularCPD(variable='Smoking', variable_card=2, values=[[0.8], [0.2]])

# Tuberculosis (T): 1% prevalence in this scenario
cpd_tb = TabularCPD(variable='Tuberculosis', variable_card=2, values=[[0.99], [0.01]])

# Lung Cancer (C) depends on Smoking
# P(C|S): [P(C=0|S=0), P(C=0|S=1)], [P(C=1|S=0), P(C=1|S=1)]
cpd_cancer = TabularCPD(variable='Lung Cancer', variable_card=2, 
                        values=[[0.99, 0.90], 
                                [0.01, 0.10]],
                        evidence=['Smoking'], evidence_card=[2])

# Bronchitis (B) depends on Smoking
cpd_bronchitis = TabularCPD(variable='Bronchitis', variable_card=2, 
                            values=[[0.70, 0.40], 
                                    [0.30, 0.60]],
                            evidence=['Smoking'], evidence_card=[2])

# X-Ray (X) depends on Lung Cancer and Tuberculosis
cpd_xray = TabularCPD(variable='X-Ray', variable_card=2,
                      values=[[0.95, 0.10, 0.05, 0.02],
                              [0.05, 0.90, 0.95, 0.98]],
                      evidence=['Lung Cancer', 'Tuberculosis'], evidence_card=[2, 2])

# Dyspnea (D) depends on Lung Cancer and Bronchitis
cpd_dyspnea = TabularCPD(variable='Dyspnea', variable_card=2,
                         values=[[0.90, 0.30, 0.20, 0.05],
                                 [0.10, 0.70, 0.80, 0.95]],
                         evidence=['Lung Cancer', 'Bronchitis'], evidence_card=[2, 2])

# 3. Add CPDs to the model and validate
medical_model.add_cpds(cpd_smoking, cpd_tb, cpd_cancer, cpd_bronchitis, cpd_xray, cpd_dyspnea)
assert medical_model.check_model()

# 4. Perform Inference
inference = VariableElimination(medical_model)

print("1. Probability of Lung Cancer given the patient is a Smoker and has Dyspnea:")
q1 = inference.query(variables=['Lung Cancer'], evidence={'Smoking': 1, 'Dyspnea': 1})
print(q1)

print("\n2. Probability of Tuberculosis given an Abnormal X-Ray (Diagnostic Reasoning):")
q2 = inference.query(variables=['Tuberculosis'], evidence={'X-Ray': 1})
print(q2)
