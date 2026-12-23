// Abramowitz-Stegun 7.1.26, matching the Metal GELU.
float gelu(float x) {
    float z = x*0.7071067811865475;
    float t = 1.0/(1.0+0.3275911*abs(z));
    float p = t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
    return 0.5*x*(1.0+sign(z)*(1.0-p*exp(-z*z)));
}
