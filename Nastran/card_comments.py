from __future__ import annotations


CARD_COMMENT_LINES: dict[str, list[str]] = {
    "MAT1": [
        "$ MAT1 fields: MID, E, G, NU, RHO\n",
    ],
    "PSHELL": [
        "$ PSHELL fields: PID, MID1, T\n",
    ],
    "GRID": [
        "$ GRID fields: NID, CP, X1, X2, X3, CD, PS, SEID\n",
    ],
    "CTRIA3": [
        "$ CTRIA3 fields: EID, PID, G1, G2, G3\n",
    ],
    "CQUAD4": [
        "$ CQUAD4 fields: EID, PID, G1, G2, G3, G4\n",
    ],
    "PBAR": [
        "$ PBAR fields: PID, MID, A, I1, I2, J, NSM\n",
    ],
    "PBEAM": [
        "$ PBEAM fields: PID, MID, X/XB, SO, A, I1, I2, I12, J, ...\n",
    ],
    "CBAR": [
        "$ CBAR fields: EID, PID, GA, GB, X1, X2, X3, OFFT, PA, PB\n",
    ],
    "CBEAM": [
        "$ CBEAM fields: EID, PID, GA, GB, X1, X2, X3, OFFT, BIT, PA, PB\n",
    ],
    "CONM2": [
        "$ CONM2 fields: EID, G, CID, M, X1, X2, X3, I11, I21, I22, I31, I32, I33\n",
    ],
    "SUPORT1": [
        "$ SUPORT1 fields: SID, ID1, C1, ID2, C2, ID3, C3, ...\n",
    ],
    "EIGRL": [
        "$ EIGRL fields: SID, V1, V2, ND, MSGLVL, MAXSET, SHFSCL, NORM, ...\n",
    ],
    "AEROS": [
        "$ AEROS fields: ACSID, RCSID, CREF, BREF, SREF\n",
    ],
    "AEGRID": [
        "$ AEGRID fields: ID, CP, X, Y, Z\n",
    ],
    "AETRIA3": [
        "$ AETRIA3 fields: EID, CMPID, G1, G2, G3\n",
    ],
    "AEQUAD4": [
        "$ AEQUAD4 fields: EID, CMPID, G1, G2, G3, G4\n",
    ],
    "AEPARM": [
        "$ AEPARM fields: ID, LABEL, UNITS\n",
    ],
    "AESTAT": [
        "$ AESTAT fields: ID, LABEL\n",
    ],
    "UXVEC": [
        "$ UXVEC fields (line 1): ID\n",
        "$ UXVEC fields (line 2+): LABEL1, UX1, LABEL2, UX2, LABEL3, UX3, ...\n",
    ],
    "AEPRESS": [
        "$ AEPRESS fields: MACH, SYMXZ, SYMXY, UXID, DMIJ, DMIJI\n",
    ],
    "TRIM": [
        "$ TRIM fields (line 1): ID, MACH, Q, LABEL1, UX1, LABEL2, UX2, AEQR\n",
        "$ TRIM fields (line 2+): LABEL3, UX3, LABEL4, UX4, ...\n",
    ],
    "DMIJ": [
        "$ DMIJ header fields: NAME, 0, IFO, TIN, TOUT, POLAR, NCOL\n",
        "$ DMIJ column fields: NAME, GJ, CJ, G1, C1, A1, G2, C2, A2, ...\n",
    ],
    "AELIST": [
        "$ AELIST fields: SID, ID1, ID2, ID3, ... or THRU ranges\n",
    ],
    "SET1": [
        "$ SET1 fields: SID, ID1, ID2, ID3, ... or THRU ranges\n",
    ],
    "SPLINE6": [
        "$ SPLINE6 fields (line 1): EID, CAERO, AELIST, SETG, DZ, METHOD, USAGE\n",
        "$ SPLINE6 fields (line 2): VSTYPE, VSLIST, I2VNUM, D2VNUM, METHVS, DZR, METHCON, NGRID, ELTOL, NCYCLE, AUGWEI\n",
    ],
    "RBE3": [
        "$ RBE3 fields: EID, REFG, REFC, WT1, C1, G1, G2, G3, ...\n",
    ],
}


def select_card_comments(*card_names: str) -> dict[str, list[str]]:
    return {
        card_name: CARD_COMMENT_LINES[card_name]
        for card_name in card_names
        if card_name in CARD_COMMENT_LINES
    }
