#pragma once
#include <optix.h>

struct Params {
    OptixTraversableHandle gas;      // GAS contains 
    const float3 *pts;               // origine des rayons (barycentre decale le long de la normale)
    const float3 *nin;               // normale unitaire orientee vers l'interieur du domaine
    unsigned     *bits;              // bitset triangulaire : 1 bit par paire (i<j)
    unsigned long long numPairs;     // N(N-1)/2
    unsigned long long k0;           // offset du chunk
    unsigned      N;                 // nombre d'elements
    float         tminRel;           // tmin = tminRel * L
    float         tmaxRel;           // tmax = tmaxRel * L (ex 1-1e-5)
};