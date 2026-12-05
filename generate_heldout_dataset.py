"""Build a deterministic 100-item held-out scientific evaluation set.

Do not use these items for verifier tuning or GRPO training. Standard library only.
"""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path

SEED = 2027
D = Decimal
STEP = D('0.001')
TOL = D('0.0005')


def make_templates(r):
    """Yield (category, topic, difficulty, question, unit, formula, exact, crosscheck).

    The second numerical calculation is a float cross-check, not independent
    scientific validation. All quantities in the question are exact inputs.
    """
    a, v, t = D(r.randint(3, 9)), D(r.randint(12, 30)), D(r.randint(5, 17))/10
    yield ('physics', 'reaction_and_braking', 'intermediate',
           f'A vehicle travels at {v} m/s. The driver reacts for {t} s at constant speed, then brakes with constant deceleration magnitude {a} m/s^2 until stopped. Find the total stopping distance in m.',
           'm', 'd = v*t + v^2/(2*a)', v*t+v*v/(2*a), float(v*t)+0.5*float(v)*float(v/a))
    a, b, v = map(D, (r.randint(3, 18), r.randint(4, 25), r.randint(6, 30)))
    yield ('physics', 'parallel_circuit_power', 'hard',
           f'Two ideal resistors of {a} ohm and {b} ohm are connected in parallel across a {v} V ideal DC source. Find the total electrical power dissipated in W.',
           'W', 'P = V^2*(1/R1+1/R2)', v*v*(1/a+1/b), float(v)**2/float(a*b/(a+b)))
    rho, vol, mass = D(r.randint(900, 1100)), D(r.randint(2, 8))/100, D(r.randint(10, 25))
    yield ('physics', 'submerged_net_force', 'intermediate',
           f'A fully submerged object of volume {vol} m^3 and mass {mass} kg is released from rest in a liquid of density {rho} kg/m^3. Ignore drag and use g = 9.81 m/s^2. Find the signed net vertical force in N, positive upward.',
           'N', 'F = (rho*V-m)*g', (rho*vol-mass)*D('9.81'), float(rho*vol)*9.81-float(mass)*9.81)
    k, x, m = D(r.randint(50, 300)), D(r.randint(2, 9))/10, D(r.randint(2, 8))
    yield ('physics', 'spring_launch_speed', 'hard',
           f'A spring of constant {k} N/m is compressed by {x} m and launches a {m} kg block from rest along a frictionless horizontal track. All stored spring energy becomes kinetic energy. Find the launch speed in m/s.',
           'm/s', 'v = sqrt(k*x^2/m)', (k*x*x/m).sqrt(), float(x)*math.sqrt(float(k/m)))

    h, o = D(r.randint(3, 25))/10, D(r.randint(2, 16))/10
    yield ('chemistry', 'limiting_reagent_water', 'intermediate',
           f'For the complete reaction 2 H2 + O2 -> 2 H2O, {h} mol H2 reacts with {o} mol O2. Assume no side reactions and 100% yield. Find the maximum amount of H2O produced in mol.',
           'mol', 'n_H2O = 2*min(n_H2/2,n_O2)', 2*min(h/2,o), min(float(h),2*float(o)))
    c1, c2, v1, v2 = D(r.randint(2, 18))/10, D(r.randint(2, 18))/10, D(r.randint(10, 45))/100, D(r.randint(10, 45))/100
    yield ('chemistry', 'solution_mixing', 'intermediate',
           f'Mix {v1} L of a {c1} mol/L sodium chloride solution with {v2} L of a {c2} mol/L sodium chloride solution. Volumes are additive and no reaction occurs. Find the final concentration in mol/L.',
           'mol/L', 'C = (C1*V1+C2*V2)/(V1+V2)', (c1*v1+c2*v2)/(v1+v2), float(c1)+float((c2-c1)*v2/(v1+v2)))
    p, v, temp = map(D,(r.randint(80, 200),r.randint(2, 20),r.randint(280, 360)))
    yield ('chemistry', 'ideal_gas_amount', 'intermediate',
           f'An ideal gas occupies {v} L at absolute pressure {p} kPa and temperature {temp} K. Use R = 8.314 kPa*L/(mol*K). Find the amount of gas in mol.',
           'mol', 'n = P*V/(R*T)', p*v/(D('8.314')*temp), float(p/D('8.314'))*float(v/temp))
    acid, base, vb = D(r.randint(10, 40)), D(r.randint(5, 25))/100, D(r.randint(15, 50))
    yield ('chemistry', 'diprotic_acid_titration', 'hard',
           f'Complete neutralization of {acid} mL of a sulfuric acid solution requires {vb} mL of {base} mol/L NaOH. Assume H2SO4 + 2 NaOH -> Na2SO4 + 2 H2O and exact equivalence. Find the initial H2SO4 concentration in mol/L.',
           'mol/L', 'C_acid = C_base*V_base/(2*V_acid)', base*vb/(2*acid), float(base/2)*float(vb/acid))

    e = D(r.randint(12, 90))/10
    yield ('unit_conversion', 'specific_energy_conversion', 'intermediate',
           f'Convert a specific energy of {e} kWh/kg to J/g. Use 1 kWh = 3600000 J and 1 kg = 1000 g.',
           'J/g', 'x_J/g = x_kWh/kg*3600000/1000', e*3600, float(e)*1000*3600/1000)
    flow = D(r.randint(15, 150))/10
    yield ('unit_conversion', 'volumetric_flow_conversion', 'easy',
           f'Convert a volumetric flow rate of {flow} L/min to cm^3/s. Use 1 L = 1000 cm^3 and 1 min = 60 s.',
           'cm^3/s', 'Q = Q_L/min*1000/60', flow*1000/60, float(flow/60)*1000)
    pressure = D(r.randint(3, 80))/10
    yield ('unit_conversion', 'pressure_gradient_conversion', 'easy',
           f'Convert a pressure gradient of {pressure} kPa/m to Pa/cm. Use 1 kPa = 1000 Pa and 1 m = 100 cm.',
           'Pa/cm', 'x = x_kPa/m*1000/100', pressure*10, float(pressure)*1000/100)
    load = D(r.randint(3, 80))/10
    yield ('unit_conversion', 'areal_mass_conversion', 'intermediate',
           f'Convert a surface mass loading of {load} mg/cm^2 to kg/m^2. Use 1 mg = 0.000001 kg and 1 cm = 0.01 m.',
           'kg/m^2', 'x = x_mg/cm^2*1e-6/(0.01)^2', load/100, float(load)*1e-6/1e-4)

    n1,n2,x1,x2 = map(D,(r.randint(5,30),r.randint(5,30),r.randint(10,45),r.randint(10,45)))
    yield ('scientific_math', 'pooled_weighted_mean', 'intermediate',
           f'A group of {n1} samples has mean mass {x1} g. A separate group of {n2} samples has mean mass {x2} g. Find the pooled mean mass in g.',
           'g', 'mean = (n1*x1+n2*x2)/(n1+n2)', (n1*x1+n2*x2)/(n1+n2), float(x1)+float(n2/(n1+n2))*float(x2-x1))
    s1,s2 = D(r.randint(2,20))/10,D(r.randint(2,20))/10
    yield ('scientific_math', 'independent_uncertainty', 'hard',
           f'Two independent length measurements have standard uncertainties {s1} cm and {s2} cm. Their sum is reported. Using quadrature (square root of the sum of squared uncertainties), find the combined standard uncertainty in cm.',
           'cm', 'u = sqrt(u1^2+u2^2)', (s1*s1+s2*s2).sqrt(), math.hypot(float(s1),float(s2)))
    a,b,c,t1,t2 = map(D,(r.randint(1,12),r.randint(1,12),r.randint(1,12),r.randint(1,5),r.randint(1,5)))
    yield ('scientific_math', 'nonuniform_trapezoid_integration', 'hard',
           f'A flow rate is {a} L/s at time 0 s, {b} L/s at {t1} s, and {c} L/s at {t1+t2} s. Assume the flow rate is linear between measurements. Find the total volume in L using trapezoidal integration.',
           'L', 'V = (a+b)*t1/2+(b+c)*t2/2', ((a+b)*t1+(b+c)*t2)/2, float(a*t1+(b-a)*t1/2+b*t2+(c-b)*t2/2))
    x0,x1,y0,y1 = map(D,(r.randint(1,5),r.randint(12,25),r.randint(5,20),r.randint(30,70)))
    x = D(r.randint(int(x0)+1,int(x1)-1))
    yield ('scientific_math', 'linear_interpolation', 'intermediate',
           f'A linear calibration curve passes through ({x0}, {y0}) and ({x1}, {y1}). Both axes are dimensionless. Estimate the y value at x = {x} by linear interpolation.',
           'dimensionless', 'y = y0+(y1-y0)*(x-x0)/(x1-x0)', y0+(y1-y0)*(x-x0)/(x1-x0), float((y0*(x1-x)+y1*(x-x0))/(x1-x0)))

    mass,p1,p2 = D(r.randint(10,80)),D(r.randint(55,95))/100,D(r.randint(55,95))/100
    yield ('scientific_reasoning', 'sequential_recovery_yield', 'intermediate',
           f'A purification process starts with {mass} g of a target compound. Step 1 retains {p1*100}% of that compound and step 2 retains {p2*100}% of the amount entering step 2. Find the final recovered mass in g.',
           'g', 'm = m0*p1*p2', mass*p1*p2, float(mass)-float(mass*(1-p1)+mass*p1*(1-p2)))
    t,b,c,d = map(D,(r.randint(25,50),r.randint(5,20),r.randint(18,35),r.randint(5,15)))
    yield ('scientific_reasoning', 'control_adjusted_change', 'intermediate',
           f'A treatment group changes from {b} mg/L to {t} mg/L. A control group changes from {d} mg/L to {c} mg/L over the same period. Find the treatment group change minus the control group change in mg/L (retain the sign).',
           'mg/L', 'effect = (T_after-T_before)-(C_after-C_before)', (t-b)-(c-d), float((t-c)-(b-d)))
    a,blank,slope,df = D(r.randint(30,90))/100,D(r.randint(1,12))/100,D(r.randint(2,8))/100,D(r.randint(2,6))
    yield ('scientific_reasoning', 'blank_corrected_calibration', 'hard',
           f'A sample was diluted by a factor of {df} (original concentration divided by {df}). Its dimensionless absorbance is {a}; the reagent blank absorbance is {blank}. The linear calibration is blank-corrected absorbance = {slope} times concentration expressed in mg/L. Find the original sample concentration in mg/L.',
           'mg/L', 'C_original = (A_sample-A_blank)*dilution/slope', (a-blank)*df/slope, float(a*df/slope-blank*df/slope))
    count,area,total = D(r.randint(10,70)),D(r.randint(2,9)),D(r.randint(12,40))
    yield ('scientific_reasoning', 'area_scaled_population_density', 'intermediate',
           f'A survey counts {count} organisms in a representative {area} m^2 quadrat. Assume constant mean density across a total area of {total} m^2. Estimate the expected number of organisms in the total area (a dimensionless numerical estimate; do not round to a whole organism).',
           'dimensionless', 'N = count*total_area/sample_area', count*total/area, float(count/area)*float(total))


def generate():
    rng = random.Random(SEED)
    groups = {}
    seen = set()
    with localcontext() as ctx:
        ctx.prec = 45
        for _ in range(100):
            for cat, topic, difficulty, question, unit, formula, exact, check in make_templates(rng):
                group = groups.setdefault((cat,topic), [])
                if len(group) == 5 or question in seen:
                    continue
                if not exact.is_finite() or not math.isclose(float(exact), check, rel_tol=1e-12, abs_tol=1e-10):
                    raise ValueError(f'Calculation cross-check failed: {topic}')
                rounded = exact.quantize(STEP, rounding=ROUND_HALF_UP)
                # Avoid exact half-step ties and near-boundary cases; do not tune the verifier.
                if TOL-abs(rounded-exact) < D('0.00000001'):
                    continue
                seen.add(question)
                group.append(dict(category=cat,topic=topic,difficulty=difficulty,
                    question=question+' Round to three decimal places using round-half-up.',
                    answer=float(rounded),unit=unit,formula=formula,tolerance=float(TOL),
                    exact_answer=str(exact),rounding='half_up',decimal_places=3,
                    dataset_version='heldout_v1'))
            if len(groups)==20 and all(len(g)==5 for g in groups.values()):
                break
    rows=[]
    counts=Counter()
    for (cat,_), group in groups.items():
        if len(group)!=5:
            raise ValueError('Insufficient distinct items')
        for row in group:
            counts[cat]+=1
            rows.append({'id':f'heldout_{cat}_{counts[cat]:03d}',**row})
    assert len(rows)==100 and len({r['id'] for r in rows})==100
    assert len({r['question'] for r in rows})==100
    assert len(counts)==5 and all(n==20 for n in counts.values())
    assert len(Counter(r['topic'] for r in rows))==20
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('data/scientific_heldout.json'))
    parser.add_argument('--development',type=Path,default=Path('data/scientific_problems.json'))
    args=parser.parse_args()
    rows=generate()
    if args.development.exists():
        if args.output.resolve()==args.development.resolve():
            raise ValueError('Refusing to overwrite the development dataset.')
        dev=json.loads(args.development.read_text())
        topics=set(r['topic'] for r in dev)&set(r['topic'] for r in rows)
        overlap=set(r['question'] for r in dev)&set(r['question'] for r in rows)
        ids=set(r['id'] for r in dev)&set(r['id'] for r in rows)
        if overlap or ids:
            raise ValueError('Development set has duplicate questions or IDs.')
        print('Exact topic-name overlaps:', sorted(topics))
        print('No exact question or ID overlap with development set.')
        print('Review structural overlap manually; topic labels alone do not establish disjointness.')
    else:
        print('Development file unavailable; overlap not checked.')
    payload=(json.dumps(rows,indent=2,ensure_ascii=False)+'\n').encode('utf-8')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists() and args.output.read_bytes()!=payload:
        raise FileExistsError(f'Refusing to change existing dataset: {args.output}')
    args.output.write_bytes(payload)
    print('Questions:',len(rows))
    print('Categories:',dict(Counter(r['category'] for r in rows)))
    print('Difficulty:',dict(Counter(r['difficulty'] for r in rows)))
    print('Templates:',len(set(r['topic'] for r in rows)))
    print('SHA-256:',hashlib.sha256(payload).hexdigest())
    print('Saved:',args.output)

if __name__=='__main__':
    main()
