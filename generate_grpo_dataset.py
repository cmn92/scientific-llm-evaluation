"""Generate isolated, deterministic GRPO train/validation/final-test splits.

Standard library only for generation. --check-reward uses the project's frozen
scientific evaluator plus Reward V2; it does not invoke any model or API.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from decimal import Decimal as D, ROUND_HALF_UP, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEP = D('0.001')
TOL = D('0.0005')
SEEDS = {'train': 62001, 'validation': 62002, 'test': 62003}
SIZES = {'train': 50, 'validation': 5, 'test': 10}  # examples per template
SUFFIX = ' Round to three decimal places using round-half-up; report the requested unit if applicable.'


def train_templates(r):
    def n(a,b): return D(r.randint(a,b))
    def q(a,b): return n(a,b)/10
    m,u,v=n(2,30),n(-12,12),n(-12,24)
    yield 'physics','signed_impulse','easy',f'A {m} kg object changes its signed velocity from {u} m/s to {v} m/s along one axis. Find the signed net impulse in N*s.', 'N*s','J=m*(v-u)',m*(v-u)
    m,v=n(2,30),q(12,160)
    yield 'physics','translational_kinetic_energy','easy',f'A {m} kg object travels at {v} m/s. Find its translational kinetic energy in J.', 'J','K=m*v^2/2',m*v*v/2
    u,a,t=q(0,80),q(5,60),q(10,90)
    yield 'physics','accelerated_displacement','intermediate',f'A particle has initial speed {u} m/s along a straight line and constant acceleration {a} m/s^2 in the same direction for {t} s. Find its displacement in m.', 'm','s=u*t+a*t^2/2',u*t+a*t*t/2
    a,b,v=n(2,40),n(2,40),n(6,90)
    yield 'physics','series_resistor_voltage','intermediate',f'Ideal resistors R1={a} ohm and R2={b} ohm are in series across an ideal {v} V DC source. Find the voltage drop across R2 in V.', 'V','V2=V*R2/(R1+R2)',v*b/(a+b)
    m,mm=q(10,500),n(18,180)
    yield 'chemistry','mass_to_amount','easy',f'A pure compound has mass {m} g and molar mass {mm} g/mol. Find the amount of compound in mol.', 'mol','n=m/M',m/mm
    c,v=q(1,30),n(20,950)
    yield 'chemistry','solute_amount_from_molarity','easy',f'A solution has concentration {c} mol/L and volume {v} mL. Find the dissolved solute amount in mol. Use 1000 mL=1 L.', 'mol','n=C*V/1000',c*v/1000
    c,v,f=q(2,30),n(20,150),n(2,8)
    yield 'chemistry','single_step_dilution','intermediate',f'Dilute {v} mL of a {c} mol/L solution to a final volume of {v*f} mL with pure solvent. No solute is lost. Find final concentration in mol/L.', 'mol/L','C2=C1*V1/V2',c/f
    sol,water=q(10,500),q(100,900)
    yield 'chemistry','solute_mass_percent','easy',f'Dissolve {sol} g of solute in {water} g of water with no mass loss. Find solute mass percentage in %.', '%','w=100*m_solute/(m_solute+m_water)',100*sol/(sol+water)
    v=q(10,1500)
    yield 'unit_conversion','road_speed_conversion','easy',f'Convert {v} km/h to m/s. Use 1 km=1000 m and 1 h=3600 s.', 'm/s','v=x/3.6',v/D('3.6')
    x=q(10,900)
    yield 'unit_conversion','density_gcm3_to_kgm3','easy',f'Convert a density of {x} g/cm^3 to kg/m^3. Use 1 g=0.001 kg and 1 cm=0.01 m.', 'kg/m^3','rho=x*1000',x*1000
    x=q(-400,1200)
    yield 'unit_conversion','celsius_to_kelvin','easy',f'Convert {x} degrees Celsius to absolute temperature in K. Use T(K)=T(C)+273.15.', 'K','T=x+273.15',x+D('273.15')
    x=q(5,5000)
    yield 'unit_conversion','energy_kwh_to_kj','easy',f'Convert {x} kWh to kJ. Use 1 kWh=3600 kJ.', 'kJ','E=x*3600',x*3600
    vals=[n(1,99) for _ in range(5)]
    yield 'scientific_math','arithmetic_mean_measurements','easy',f'Five mass measurements in g are {", ".join(map(str,vals))}. Find their arithmetic mean in g.', 'g','mean=sum(x)/5',sum(vals)/5
    x,p=n(10,800),n(1,99)
    yield 'scientific_math','percentage_of_quantity','easy',f'A sample has mass {x} g. A component represents {p}% of this mass. Find the component mass in g.', 'g','m=x*p/100',x*p/100
    a,b=n(5,200),n(5,300)
    yield 'scientific_math','signed_percent_change','intermediate',f'A measured concentration changes from {a} to {b} mg/L. Find signed percentage change relative to the initial value, in %.', '%','change=100*(b-a)/a',100*(b-a)/a
    x,p=n(5,80),n(2,6)
    yield 'scientific_math','integer_power_scaling','intermediate',f'A dimensionless measurement is initially {x}. A mathematical model predicts it should be multiplied by 1.2 at each of {p} steps. Find the final dimensionless measurement.', 'dimensionless','y=x*1.2^p',x*D('1.2')**int(p)
    x,p=n(20,800),n(1,6)
    yield 'scientific_reasoning','integer_half_lives','intermediate',f'A radioactive sample initially contains {x} g of undecayed material. Exactly {p} half-lives elapse. Find the remaining undecayed mass in g.', 'g','m=x/2^p',x/(D(2)**int(p))
    e,p=n(50,1000),n(10,95)
    yield 'scientific_reasoning','useful_energy_from_efficiency','easy',f'A device receives {e} J of energy and converts {p}% of it to useful output. Find useful energy in J.', 'J','Euseful=E*p/100',e*p/100
    p,t=n(10,300),q(10,300)
    yield 'scientific_reasoning','constant_power_energy','easy',f'A constant-power laboratory device operates at {p} W for {t} s. Find the energy consumed in J (1 W=1 J/s).', 'J','E=P*t',p*t
    total,success=n(20,500),n(1,19)
    yield 'scientific_reasoning','observed_success_percentage','easy',f'Of {total} experimental trials, exactly {success} succeed. Find the observed success percentage in %.', '%','p=100*success/total',100*success/total


def test_templates(r):
    # Different formula families from the new training/validation split.
    def n(a,b): return D(r.randint(a,b))
    def q(a,b): return n(a,b)/10
    m1,m2,u,v=n(2,30),n(2,30),n(-15,20),n(-15,20)
    yield 'physics','inelastic_collision_final_velocity','intermediate',f'Two objects of masses {m1} kg and {m2} kg have signed velocities {u} m/s and {v} m/s along the same axis. They collide and stick together. External impulse is negligible. Find the signed common velocity in m/s.', 'm/s','v_f=(m1*u+m2*v)/(m1+m2)',(m1*u+m2*v)/(m1+m2)
    m1,m2,c1,c2,t1,t2=n(1,10),n(1,10),n(400,900),n(1000,4000),n(10,35),n(50,90)
    yield 'physics','thermal_equilibrium_two_materials','hard',f'Two bodies of masses {m1} kg and {m2} kg, with constant specific heat capacities {c1} and {c2} J/(kg*K), start at {t1} and {t2} degrees Celsius respectively. They exchange heat only with each other until equilibrium; no phase change occurs. Find equilibrium temperature in degrees Celsius.', 'degC','T=(m1*c1*T1+m2*c2*T2)/(m1*c1+m2*c2)',(m1*c1*t1+m2*c2*t2)/(m1*c1+m2*c2)
    a,b,p=q(5,90),q(5,90),n(90,300)
    yield 'chemistry','ideal_gas_partial_pressure','intermediate',f'An ideal gas mixture contains {a} mol of helium and {b} mol of nitrogen at total absolute pressure {p} kPa. Use Dalton\'s law to find helium partial pressure in kPa.', 'kPa','P_He=P_total*n_He/(n_He+n_N2)',p*a/(a+b)
    mass,purity,mm=q(50,500),n(55,95),n(50,150)
    yield 'chemistry','impure_reagent_amount','intermediate',f'A solid sample weighs {mass} g and is {purity}% by mass of the desired compound. Its molar mass is {mm} g/mol; the impurity contributes none of this compound. Find the amount of desired compound in mol.', 'mol','n=m*purity/(100*M)',mass*purity/(100*mm)
    x=q(10,999)
    yield 'unit_conversion','dynamic_viscosity_conversion','intermediate',f'Convert dynamic viscosity {x} mPa*s to Pa*s. Use 1 mPa=0.001 Pa.', 'Pa*s','mu=x/1000',x/1000
    x=q(1,999)
    yield 'unit_conversion','irradiance_conversion','intermediate',f'Convert irradiance {x} mW/cm^2 to W/m^2. Use 1 mW=0.001 W and 1 cm=0.01 m.', 'W/m^2','I=x*0.001/0.0001',x*10
    a,b,c=n(2,50),n(2,50),n(2,50)
    yield 'scientific_math','harmonic_mean','intermediate',f'Find the harmonic mean of the three positive dimensionless values {a}, {b}, and {c}. The harmonic mean is three divided by the sum of their reciprocals.', 'dimensionless','H=3/(1/a+1/b+1/c)',3/(1/a+1/b+1/c)
    s,k=q(10,200),n(3,15)
    yield 'scientific_math','standard_error_of_mean','intermediate',f'A sample of {k*k} independent measurements has sample standard deviation {s} g. Estimate the standard error of its mean in g using s/sqrt(n).', 'g','SE=s/sqrt(n)',s/k
    tp,fp=n(5,100),n(2,50)
    yield 'scientific_reasoning','positive_predictive_value','intermediate',f'A diagnostic experiment produces {tp} true positive results and {fp} false positive results. Find the fraction of positive results that are true positives (dimensionless, not a percentage).', 'dimensionless','PPV=TP/(TP+FP)',tp/(tp+fp)
    m,c,k=n(30,120),n(40,150),n(5,25)
    yield 'scientific_reasoning','capture_recapture_estimate','hard',f'In a closed population, {m} animals are initially marked and released. A later independent sample contains {c} animals, of which {k} are marked. Assume perfect mark retention and equal capture probability. Use the Lincoln-Petersen estimate to find population size as a dimensionless numerical estimate, without rounding to a whole animal.', 'dimensionless','N=M*C/R',m*c/k


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def normalize(text): return ' '.join(text.lower().split())


def generate(root):
    data = root/'data'
    existing = [data/'scientific_problems.json',data/'scientific_heldout.json']
    old = [p for path in existing for p in json.loads(path.read_text())]
    if len(old)!=200 or len({p['id'] for p in old})!=200:
        raise ValueError('Expected 200 existing benchmark records with unique IDs')
    seen_q={normalize(p['question']) for p in old}
    seen_id={p['id'] for p in old}
    old_topics={p['topic'] for p in old}
    output=data/'grpo_v1'
    if output.exists(): raise FileExistsError(f'{output} already exists; do not overwrite experimental data')
    splits={}
    with localcontext() as ctx:
        ctx.prec=45
        for split,seed in SEEDS.items():
            rng=random.Random(seed)
            groups={}
            expected_templates=10 if split=='test' else 20
            for attempt in range(10000):
                rows=(test_templates if split=='test' else train_templates)(rng)
                for cat,topic,diff,question,unit,formula,exact in rows:
                    key=(cat,topic)
                    group=groups.setdefault(key,[])
                    if len(group)>=SIZES[split]: continue
                    question+=SUFFIX
                    normalized=normalize(question)
                    if normalized in seen_q or not exact.is_finite(): continue
                    rounded=exact.quantize(STEP, rounding=ROUND_HALF_UP)
                    if TOL-abs(rounded-exact)<D('0.00000001'): continue
                    # Avoid negative zero in stored references.
                    if not rounded: rounded=abs(rounded)
                    ident=f'grpo_{split}_{topic}_{len(group)+1:03d}'
                    if ident in seen_id: raise ValueError(f'Duplicate ID {ident}')
                    group.append(dict(id=ident,category=cat,topic=topic,difficulty=diff,
                        question=question,answer=float(rounded),unit=unit,formula=formula,
                        tolerance=float(TOL),exact_answer=str(exact),rounding='half_up',
                        decimal_places=3,dataset_version='grpo_v1',split=split))
                    seen_q.add(normalized); seen_id.add(ident)
                if len(groups)==expected_templates and all(len(g)==SIZES[split] for g in groups.values()): break
            else: raise RuntimeError(f'Could not fill {split}')
            records=[p for g in groups.values() for p in g]
            rng.shuffle(records)
            assert len(records)==expected_templates*SIZES[split]
            splits[split]=records
    topics={s:{p['topic'] for p in ps} for s,ps in splits.items()}
    if topics['train']!=topics['validation'] or topics['test'] & topics['train']:
        raise ValueError('Template separation failed')
    if topics['test'] & old_topics:
        raise ValueError(f'Final-test topic name overlap with existing benchmark: {topics["test"] & old_topics}')
    output.mkdir(parents=True)
    manifest={'dataset_version':'grpo_v1','seeds':SEEDS,'rounding':'half_up',
              'decimal_places':3,'tolerance':float(TOL),
              'existing_benchmarks':{p.name:digest(p) for p in existing},
              'generator_sha256':digest(Path(__file__)), 'splits':{},
              'notes':'Exact question and ID checks; train and validation share templates. Test topic names are separate. Semantic overlap and reference correctness still require review.'}
    for split,records in splits.items():
        path=output/f'{split}.json'
        path.write_text(json.dumps(records,indent=2)+'\n')
        manifest['splits'][split]={'questions':len(records),'templates':len(topics[split]),
            'categories':dict(Counter(p['category'] for p in records)),
            'difficulty':dict(Counter(p['difficulty'] for p in records)), 'sha256':digest(path)}
        print(f'{split:12s} {len(records):4d} questions | {len(topics[split])} templates')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Exact question/ID overlap: 0 (including original benchmarks)')
    print('Final-test topic-name overlap with other splits/benchmarks: 0')
    print(f'Saved: {output}')


def check_reward(root):
    frozen=root/'frozen'/'heldout_v1'
    sys.path.insert(0,str(frozen))
    import answer_extractor, verifier
    from reward_v2 import evaluate_reward
    for module in (answer_extractor,verifier):
        if Path(module.__file__).resolve().parent!=frozen.resolve():
            raise RuntimeError(f'Unexpected module path: {module.__file__}')
    folder=root/'data'/'grpo_v1'
    manifest=json.loads((folder/'manifest.json').read_text())
    for split in SEEDS:
        path=folder/f'{split}.json'
        if digest(path)!=manifest['splits'][split]['sha256']:
            raise ValueError(f'Dataset hash mismatch: {path}')
        records=json.loads(path.read_text())
        passed=0
        for p in records:
            suffix='' if p['unit']=='dimensionless' else ' '+p['unit']
            good=f'FINAL_ANSWER: {p["answer"]}{suffix}'
            wrong=f'FINAL_ANSWER: {D(str(p["answer"]))+D("1")}{suffix}'
            a=evaluate_reward(good,p,answer_extractor.evaluate_response)
            b=evaluate_reward(wrong,p,answer_extractor.evaluate_response)
            ok=(a['reward']==1.0 and b['reward']==0.0)
            passed+=int(ok)
            if not ok: print('FAILED:',p['id'],a['reward'],b['reward'])
        print(f'{split:12s} reward sanity checks: {passed}/{len(records)}')
        if passed!=len(records): raise SystemExit('Sanity check failed; preserve the original files and investigate.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=ROOT)
    parser.add_argument('--check-reward',action='store_true')
    args=parser.parse_args()
    if args.check_reward: check_reward(args.project_root.resolve())
    else: generate(args.project_root.resolve())
