OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];

// Clifford gates
h q[0];
x q[1];
y q[2];
z q[0];
s q[1];
sdg q[2];

// T gates
t q[0];
tdg q[1];

// Two-qubit Clifford gates
cx q[0],q[1];
cz q[1],q[2];
swap q[0],q[2];

// Three-qubit gate
ccx q[0],q[1],q[2];

// Rz — special angles (should map to exact gates)
rz(pi/4) q[0];      // T
rz(-pi/4) q[1];     // T†
rz(pi/2) q[2];      // S
rz(-pi/2) q[0];     // S†
rz(pi) q[1];        // Z
rz(3*pi/4) q[2];    // S·T  (1 T gate)
rz(-3*pi/4) q[0];   // S†·T† (1 T gate)

// Rz — large equivalent angles (test normalization)
rz(9*pi/4) q[1];    // = pi/4 → T
rz(3*pi/2) q[2];    // = -pi/2 → S†
rz(3*pi) q[0];      // = pi → Z

// Rz — arbitrary angles (true rotations needing synthesis)
rz(0.1) q[1];
rz(1.234) q[2];

// Measurement
measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
