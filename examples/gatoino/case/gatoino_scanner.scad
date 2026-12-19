// Gatoino laser scanner: a two-mirror beam steerer, drawn from scratch
// ---------------------------------------------------------------------------
// Library file: gatoino_case.scad includes it and exports its parts.
//
// It takes the original Gatoino gimbal's optics and servos: a bare 6 mm 5 V
// laser diode, a 10 x 10 mm and a 50 x 10 mm mirror and two 9 g servos. Every
// joint turns on steel:
//   4  623ZZ bearings (3 x 10 x 4), two in each mirror rotor
//   1  M3 x 30 screw: the small mirror's axle
//   1  M3 threaded rod, 80 mm, an M3 nut, an M3 nyloc nut and an M3 washer:
//      the long mirror's axle, which also ties its two posts together. The
//      nut sits in a hex pocket in one post; the nyloc nut tightens against
//      the other post's flat outer face, so the rod really clamps
//   2  M3 x 6 screws: line tensioners, one on each drum
//   1  M3 x 10 screw: diode clamp
//   about 1 m of 0.3 mm Dyneema (braided PE fishing line, 20 to 30 lb)
// and two printed tension pins: while a line is tensioned, a pin through the
// frame and the drum holds that mirror square.
//
// How it steers: the diode shines along X onto the small mirror, which folds
// the beam straight up. The small mirror turns about Y, so the rising beam
// leans left or right. The long mirror above folds it forward out of the
// case and turns about X to aim it up or down.
//
// Capstan drives instead of gears: each servo carries a small capstan, and a
// Dyneema line pulls on a drum sector on the mirror rotor. The line is knotted
// through the drum at one end, wraps the capstan's helical groove about three
// times, passes straight through the capstan's centre on the way (the lock
// hole, so it can't creep round the capstan) and is clamped under a tension
// screw on the drum at the other end. The two runs cross between drum and
// capstan, one in each of the drum's two grooves. Pre-tensioned, there is no
// backlash, and the drive ratio (4.65 / 10.65) is close to the old 14:35
// gears, so one servo degree still moves the beam about 0.9 degrees.
//
// Both servos lie on their sides on the base plate, screwed by their tabs to
// low walls that are part of the plate; the plate is held to the case floor by
// six screws.
//
// Scanner coordinates: Z = 0 is the bottom of the base plate, the beam leaves
// along +Y. The case uses it mirrored (servo A on the case's left).
// ---------------------------------------------------------------------------

// ------------------------------------------------------------------ optics
sc_zA   = 16;                        // small mirror centre height
sc_zB   = 29;                        // long mirror centre height = beam exit height
sc_off  = 3.5;                       // axle sits this far behind each mirror face
sc_tmir = 1.0;                       // mirror thickness (glass); seat is this far behind the face
sc_axA  = [sc_off / sqrt(2), 0, sc_zA - sc_off / sqrt(2)];     // small mirror axle (along Y)
sc_axB  = [0, -sc_off / sqrt(2), sc_zB + sc_off / sqrt(2)];    // long mirror axle (along X)

// ------------------------------------------------------------------ bought parts
brg_d   = 10;    brg_w = 4;          // 623ZZ
brg_fit = 10.1;                      // press fit for its outer race
brg_lip = 7;                         // lip behind the bearing: clears the inner race
hub_d   = 13;
// 9 g servo (SG90 / MG90S)
sv_L    = 22.8;   sv_W = 12.2;   sv_H = 22.7;    // body: length, width, height to the top face
sv_tab  = 15.9;                                  // bottom of the mounting tabs above the servo bottom
sv_tabt = 2.5;    sv_tabL = 32.2;  sv_holes = 27.8;
sv_sh   = 5.9;                                   // shaft centre from the near end of the body
sv_spl  = 4.0;                                   // spline height above the top face
sv_spd  = 4.7;                                   // bore for the spline (push fit)

// ------------------------------------------------------------------ capstan drive
cap_r    = 4.5;                      // capstan groove root (line centre about 4.65)
cap_r0   = 4.72;  cap_a = 0.22;      // helical groove: mean radius and half-depth (crests 4.94)
cap_p    = 1.0;                      // groove pitch: one groove per wrap, right-handed
cap_fl   = 6;                        // flange radius
cap_z0   = 0.5;                      // capstan starts this far above the servo's top face
cap_mid  = 8;                        // line plane above the top face: the lock hole sits
                                     // here, clear above the servo's horn screw head
cap_lock = 1.2;                      // lock hole, straight through the centre
drum_R   = 11;                       // drum rim; a 0.5 mm V groove puts the line at about 10.65
drum_rw  = 5;                        // rim width between the capstan's flanges
drum_gap = 0.8;                      // drum rim to capstan groove (small mirror)
// the line climbs one pitch per turn: the run from the knot leaves the drum on
// one side of the drum's plane, the run to the tension screw on the other.
// Wrap = tangent-to-tangent angle + 2 full turns (1.2 turns each side of the
// lock hole), so the offsets are half the climb.
dA_g     = 1.45;                     // drum A grooves at +/- this
dB_g     = 1.35;                     // drum B grooves at +/- this

// ------------------------------------------------------------------ frame
sc_base = 4;                         // base plate thickness
sv_z    = sc_base + sv_W / 2;        // shaft height of a servo lying on its side: 10.1

// small mirror (A, pan): bearings at y 6..10 and -11.5..-7.5, drum in the plane y = -8.5
dA_y    = -8.5;
supA_f  = [10.6, 14.6];              // front support, Y
supA_b  = [-16.1, -12.1];            // back support, Y
// servo A lies behind the small mirror, shaft along +Y, capstan almost touching drum A
svA_top = dA_y - cap_mid;                                          // -12.5
svA_x   = sc_axA[0] + sqrt(pow(drum_R + cap_r + drum_gap, 2) - pow(sc_axA[2] - sv_z, 2));   // 18.4
dA_dir  = atan2(sv_z - sc_axA[2], svA_x - sc_axA[0]);               // -12 deg: drum A faces the capstan
dA_half = 38.4;                      // rim: tangent 13.4 + mirror travel 22 + 3

// long mirror (B, tilt): bearings in both ends, drum at the -X end in the plane x = -28
dB_x    = -28;
postx   = [31.1, 37.1];              // posts, |X|
// servo B lies behind the -X post, shaft along +X; the line runs up to drum B
svB_top = dB_x - cap_mid;            // -32
svB_y   = -19.1;                     // capstan B, Y
dB_dir  = atan2(sv_z - sc_axB[2], svB_y - sc_axB[1]);              // in the YZ plane, from +Y toward +Z
dB_half = 76.6;                      // rim: tangent 55.6 + mirror travel 18 + 3

// tension pins: one through the small mirror's back support into drum A, one
// through the -X post into drum B; each locks its rotor at rest (mirror at
// 45 degrees) while the line is tensioned, then comes out by its ring
pin_d    = 2.8;                      // pin: 2.8 wide, 2.4 thick (flat sides for printing)
pin_t    = 2.4;
pin_hole = 3.05;
pin_len  = 11;
pinA_r = 7.7;  pinA_a = 100;          // drum A plane: from the axle, angle from +X toward +Z
pinA   = [sc_axA[0] + pinA_r * cos(pinA_a), sc_axA[2] + pinA_r * sin(pinA_a)];      // x, z
pinB_r = 8;    pinB_a = -100;         // drum B plane: angle from +Y toward +Z
pinB   = [sc_axB[1] + pinB_r * cos(pinB_a), sc_axB[2] + pinB_r * sin(pinB_a)];      // y, z
rodB_l = 80;                         // long mirror rod: flush with the hex nut at -X, past the nyloc at +X

sc_diode = [-23, -8];                // diode clamp X range; the diode points +X
sc_dd    = 6.1;                      // diode bore
// six M3 x 8 countersunk screws come up through the case floor into the plate
sc_holes = [[-50, -40], [-34, -41], [40, -36], [42, -7], [-26, 12], [26, 12]];

// ==================================================================== drums and capstan
function sc_pol(r, a) = [r * cos(a), r * sin(a)];
module sc_sector(r, a0, a1) polygon(concat([[0, 0]], [for (i = [0:24]) sc_pol(r, a0 + (a1 - a0) * i / 24)]));

// drum outline in its own plane, angles from the first axis toward the second;
// the rim (drum_R) covers dir +/- half, the tension screw's lug runs on 8 deg past
// the low end (s = -1) or high end (s = +1)
module sc_drum2d(dir, half, s) {
    circle(r = 7);
    sc_sector(drum_R, dir - half, dir + half);
    sc_sector(10, s > 0 ? dir : dir - half - 8, s > 0 ? dir + half + 8 : dir);
}
// 3D drum: extruded along +Z from 0 to w; the rim is chamfered down to drum_rw
// (where the drum is wider) and has two V grooves at w/2 -/+ g: the knot's run
// below the plane, the tension screw's run above it
module sc_drum(dir, half, s, w, g) difference() {
    linear_extrude(w) sc_drum2d(dir, half, s);
    if (w > drum_rw) for (m = [0, 1]) translate([0, 0, m * w]) mirror([0, 0, m])
        rotate_extrude($fn = 96) polygon([[9.8 - 1, -1], [drum_R + 2, -1], [drum_R + 2, drum_R + 2 - 9.8]]);
    for (z = [w / 2 - g, w / 2 + g]) translate([0, 0, z])
        rotate_extrude($fn = 96) polygon([[drum_R - 0.5, 0], [drum_R + 1, 1.5], [drum_R + 1, -1.5]]);
    // knot hole at the far end of the rim: the line goes through to the other face
    let(a = dir - s * (half - 2)) translate(concat(sc_pol(9.3, a), [-1])) cylinder(d = 1.2, h = w + 2, $fn = 12);
    // tension screw: M3 x 6, square to the lug's end face, 8.2 from the axle
    let(a = dir + s * (half + 8)) translate(concat(sc_pol(8.2, a), [w / 2])) rotate(s > 0 ? a - 180 : a)
        rotate([-90, 0, 0]) translate([0, 0, -1]) cylinder(d = 2.6, h = 7.5);
}

// preview / check only: the tension screw's head and the line wrapped under it
module sc_drum_screw(dir, half, s, w) let(a = dir + s * (half + 8))
    translate(concat(sc_pol(8.2, a), [w / 2])) rotate(s > 0 ? a - 180 : a) rotate([90, 0, 0]) cylinder(d = 5.6, h = 2.6);

// capstan: pushes onto the servo spline, the servo's own horn screw holds it.
// Local: on the servo shaft, Z from the servo's top face.
//   z 0.5 .. 2.7    hub round the spline
//   cap_mid -3.8    lower flange (45 deg cone under it), then the helical groove,
//   .. +5           2.9 turns of line, then the top flange on a 45 deg cone
// The lock hole runs straight through the centre at cap_mid, above the screw
// head: the line goes in one side and out the other, so it can't creep round
// the capstan. The slot on the top face shows which way the hole points.
// The helix is right-handed: the line drops one pitch per turn from the knot's
// side (top) to the tension screw's side (bottom); a trough meets each mouth of
// the lock hole a quarter pitch above or below it.
module sc_capstan_helix(h)
    // limacon section: its radius goes once round the groove profile per turn;
    // a negative twist turns it into a right-handed sinusoidal groove
    linear_extrude(height = h, twist = -360 * h / cap_p, slices = ceil(h / cap_p * 60), convexity = 4)
        rotate(-360 * (cap_mid - 0.25 - (cap_mid - 2.8)) / cap_p)
        polygon([for (i = [0:59]) let(a = i * 6) (cap_r0 - cap_a * cos(a)) * [cos(a), sin(a)]]);
module sc_capstan() {
    zm = cap_mid;
    difference() {
        union() {
            translate([0, 0, cap_z0]) cylinder(r = cap_r, h = zm - 5.3 - cap_z0 + eps);
            translate([0, 0, zm - 5.3]) cylinder(r1 = cap_r, r2 = cap_fl, h = 1.5);       // 45 deg under the lower flange
            translate([0, 0, zm - 3.8]) cylinder(r = cap_fl, h = 1 + eps);
            translate([0, 0, zm - 2.8]) sc_capstan_helix(5.4 + eps);
            translate([0, 0, zm + 2.6]) cylinder(r1 = 4.6, r2 = cap_fl, h = 1.4);         // 45 deg under the top flange
            translate([0, 0, zm + 4.0 - eps]) cylinder(r = cap_fl, h = 1 + eps);
        }
        translate([0, 0, -eps]) cylinder(d = sv_spd, h = sv_spl + 0.2);
        cylinder(d = 2.3, h = 40, center = true);
        translate([0, 0, sv_spl + 1.2]) cylinder(d = 4.6, h = 20);     // horn screw head, 1 mm floor under it
        translate([0, 0, zm]) rotate([0, 90, 0]) cylinder(d = cap_lock, h = 20, center = true, $fn = 16);
        translate([-7, -0.35, zm + 4.6]) cube([14, 0.7, 1]);           // index slot along the lock hole
    }
}

// ==================================================================== mirror rotors
// small mirror rotor: mirror paddle, bearings in both ends, drum at the back
module sc_rotor_a() {
    difference() {
        union() {
            // paddle behind the mirror: rotate so the paddle's local Z is the mirror normal
            translate([0, 0, sc_zA]) rotate([0, -45, 0]) translate([0, 0, -sc_tmir])
                translate([-5.5, -5.5, -(sc_off + 2.8 - sc_tmir)]) cube([11, 11, sc_off + 2.8 - sc_tmir]);
            // front hub, y 5.5..10, on a 45 degree cone so it prints axle-up
            translate([sc_axA[0], 5.5 - eps, sc_axA[2]]) rotate([-90, 0, 0]) cylinder(d = hub_d, h = 4.5 + eps);
            translate([sc_axA[0], 1, sc_axA[2]]) rotate([-90, 0, 0]) cylinder(d1 = 4, d2 = hub_d, h = 4.5);
            // drum, y -11.5..-5.5; rotate([90,0,0]) keeps X and turns local Y into Z
            translate([sc_axA[0], -5.5 + eps, sc_axA[2]]) rotate([90, 0, 0]) sc_drum(dA_dir, dA_half, -1, 6, dA_g);
            // ear for the tension pin, above the axle
            translate([sc_axA[0], -5.5 + eps, sc_axA[2]]) rotate([90, 0, 0]) linear_extrude(6) sc_sector(10.5, pinA_a - 19, pinA_a + 19);
        }
        translate([pinA[0], -5, pinA[1]]) rotate([90, 0, 0]) cylinder(d = pin_hole, h = 7.5, $fn = 20);
        translate([sc_axA[0], 0, sc_axA[2]]) rotate([90, 0, 0]) {
            cylinder(d = 4, h = 40, center = true);
            translate([0, 0, -10 - eps]) cylinder(d = brg_fit, h = brg_w);          // front bearing, y 6..10
            translate([0, 0, -6 - eps]) cylinder(d = brg_lip, h = 0.5 + 2 * eps);
            translate([0, 0, 11.5 - brg_w + eps]) cylinder(d = brg_fit, h = brg_w);  // back bearing, y -11.5..-7.5
            translate([0, 0, 7.5 - 1]) cylinder(d = brg_lip, h = 1 + 2 * eps);
        }
        // keep the mirror face clear
        translate([0, 0, sc_zA]) rotate([0, -45, 0]) translate([-8, -5.6, -sc_tmir]) cube([16, 11.2, 10]);
    }
}

// long mirror rotor: mirror paddle, bearings in both ends, drum at the -X end
module sc_rotor_b() {
    difference() {
        union() {
            translate([0, 0, sc_zB]) rotate([-135, 0, 0]) translate([0, 0, -sc_tmir])
                translate([-25.5, -5.5, -(sc_off + 2.8 - sc_tmir)]) cube([51, 11, sc_off + 2.8 - sc_tmir]);
            translate([25.5 - eps, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) cylinder(d = hub_d, h = 5 + eps);
            translate([21, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) cylinder(d1 = 4, d2 = hub_d, h = 4.5);
            // drum: rotate([0,-90,0]) sends local Z to -X and local X to Z; the mirror
            // across the diagonal makes the 2D outline read (Y, Z)
            translate([-25.5 + eps, sc_axB[1], sc_axB[2]]) rotate([0, -90, 0]) mirror([1, -1, 0])
                sc_drum(dB_dir, dB_half, 1, 5, dB_g);
        }
        translate([0, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) {
            cylinder(d = 4, h = 80, center = true);
            for (s = [-1, 1]) {
                translate([0, 0, s > 0 ? 30.5 - brg_w + eps : -30.5 - eps]) cylinder(d = brg_fit, h = brg_w);
                translate([0, 0, s > 0 ? 25.5 - eps : -26.5 - eps]) cylinder(d = brg_lip, h = 1 + 2 * eps);
            }
        }
        translate([0, 0, sc_zB]) rotate([-135, 0, 0]) translate([-25.6, -8, -sc_tmir]) cube([51.2, 16, 10]);
        // tension pin B
        translate([-31, pinB[0], pinB[1]]) rotate([0, 90, 0]) cylinder(d = pin_hole, h = 5.4, $fn = 20);
    }
}

// ==================================================================== frame
// servo local frame: shaft on the origin along +Z, top face at Z = 0, body
// toward -Z, length along X (shaft 5.9 from the -X end), width along Y.
// Both servos are placed so that local +Y points down into the base plate.
module sv_place_a() translate([svA_x, svA_top, sv_z]) rotate([-90, 0, 0]) children();
module sv_place_b() translate([svB_top, svB_y, sv_z]) multmatrix([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]) children();
sv_tz  = sv_tab - sv_H;              // -6.8: underside of the tabs
sv_tx  = [-sv_sh - (sv_tabL - sv_L) / 2, -sv_sh + sv_L + (sv_tabL - sv_L) / 2];   // tab ends
sv_hx  = [-sv_sh + sv_L / 2 - sv_holes / 2, -sv_sh + sv_L / 2 + sv_holes / 2];    // tab screws
// the wall the tabs screw to: 4 mm thick, from the plate's underside to 3 mm
// above the servo; open at the top so the servo drops in
module sv_wall() difference() {
    translate([sv_tx[0] - 2.5, -sv_W / 2 - 3, sv_tz - 4]) cube([sv_tx[1] - sv_tx[0] + 5, sv_W + 3 + sc_base, 4]);
    translate([-sv_sh - 0.3, -sv_W / 2 - 4, sv_tz - 5]) cube([sv_L + 0.6, sv_W + 4.3, 6]);
}
module sv_wall_cut() for (x = sv_hx) translate([x, 0, sv_tz - 5]) cylinder(d = 1.8, h = 6);   // M2 self-tappers

// A-frame post for the long mirror; s = +1 or -1 for the side
module sc_post(s, y0, y1) {
    x0 = s > 0 ? postx[0] : -postx[1];
    translate([x0, 0, 0]) rotate([90, 0, 90]) linear_extrude(postx[1] - postx[0]) hull() {
        translate([y0, 0]) square([y1 - y0, sc_base]);
        translate([sc_axB[1], sc_axB[2]]) circle(r = 5);
    }
    // ring that only touches the bearing's inner race
    translate([s * 30.5, sc_axB[1], sc_axB[2]]) rotate([0, s * 90, 0]) cylinder(d = 5.5, h = postx[0] - 30.5 + eps);
}

module sc_plate2d() {
    rrect(-38.5, -9, 46, 12, 3);                  // front: posts, small mirror, diode
    rrect(-31.5, -9, 46, 15, 3);                  // (corner trimmed for the case's window rail)
    rrect(-56, -44, -29, -5.5, 3);                // servo B (its far end overhangs: the floor's cable lane runs past it)
    rrect(4, svA_top - sv_H - 1, 46, -6, 3);         // servo A
    rrect(-4, -18, 9, 0, 2);                      // small mirror's back support
}

module sc_frame() {
    difference() {
        union() {
            linear_extrude(sc_base) sc_plate2d();
            // small mirror supports: front (threaded) and back (the screw head rests on it)
            translate([sc_axA[0] - 5, supA_f[0], 0]) cube([10, supA_f[1] - supA_f[0], 16.5]);
            hull() {
                translate([sc_axA[0] - 5, supA_b[0], 0]) cube([10, supA_b[1] - supA_b[0], sc_axA[2]]);
                translate([sc_axA[0], supA_b[0], sc_axA[2]]) rotate([-90, 0, 0]) cylinder(r = 5, h = supA_b[1] - supA_b[0]);
            }
            // tower on the back support for tension pin A
            translate([pinA[0] - 2.8, supA_b[0], 10]) cube([5.6, supA_b[1] - supA_b[0], pinA[1] + 2.8 - 10]);
            for (y = [supA_f[0], supA_b[1]]) translate([sc_axA[0], y, sc_axA[2]])
                rotate([y > 0 ? 90 : -90, 0, 0]) cylinder(d = 5.5, h = 0.6 + eps);
            // long mirror posts, each joined to its servo's wall
            sc_post(1, -8.5, 10);
            sc_post(-1, -6.5, 10);
            translate([postx[1] - eps, -8.5, 0]) cube([44.5 - postx[1], 4.5, 14]);             // +X post to servo A wall
            translate([40.5, svA_top + sv_tz - 3, 0]) cube([4, -4 - (svA_top + sv_tz - 3), 14]);   // ... and on to its wall
            translate([svB_top + sv_tz - 3, -7.5, 0]) cube([-(svB_top + sv_tz - 3) - postx[1] + eps, 2.5, 14]);   // -X post to servo B wall
            // diode clamp
            translate([sc_diode[0], -5, 0]) cube([sc_diode[1] - sc_diode[0], 10, sc_zA + 7]);
            // servo walls
            sv_place_a() sv_wall();
            sv_place_b() sv_wall();
            // bosses for the floor screws
            for (p = sc_holes) translate([p[0], p[1], 0]) cylinder(d = 7, h = sc_base + 2);
        }
        // small mirror axle: M3 x 30 from the back, threading into both supports
        translate([sc_axA[0], supA_b[0] - 1, sc_axA[2]]) rotate([-90, 0, 0]) cylinder(d = 2.6, h = supA_f[1] - supA_b[0] + 2);
        // long mirror rod: threads through both posts. The -X post holds an M3 nut in
        // a hex pocket; the +X post's outer face is flat for a washer and a nyloc
        // nut, so tightening the nyloc clamps both posts onto the bearings' inner rings
        translate([0, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) {
            cylinder(d = 2.6, h = 2 * postx[1] + 2, center = true);
            translate([0, 0, -postx[1] - eps]) cylinder(d = 6.4, h = 2.4 + eps, $fn = 6);
        }
        // tension pin holes: A through the back support's tower, B through the -X post
        translate([pinA[0], supA_b[0] - 1, pinA[1]]) rotate([-90, 0, 0]) cylinder(d = pin_hole, h = supA_b[1] - supA_b[0] + 2, $fn = 20);
        translate([-postx[1] - 1, pinB[0], pinB[1]]) rotate([0, 90, 0]) cylinder(d = pin_hole, h = postx[1] - postx[0] + 2, $fn = 20);
        // diode bore, slit and clamp screw
        translate([sc_diode[0] - 1, 0, sc_zA]) rotate([0, 90, 0]) cylinder(d = sc_dd, h = sc_diode[1] - sc_diode[0] + 2);
        translate([sc_diode[0] + 2, -0.5, sc_zA]) cube([sc_diode[1] - sc_diode[0] - 4, 1, 10]);
        translate([(sc_diode[0] + sc_diode[1]) / 2, 0, sc_zA + 5]) rotate([90, 0, 0]) {
            cylinder(d = 3.3, h = 7);
            translate([0, 0, -7]) cylinder(d = 2.6, h = 7);
            translate([0, 0, 4]) cylinder(d = 6, h = 5);
        }
        // servo tab screws
        sv_place_a() sv_wall_cut();
        sv_place_b() sv_wall_cut();
        // floor screw pilots from below
        for (p = sc_holes) translate([p[0], p[1], -1]) cylinder(d = 2.6, h = sc_base + 2);
        // drum A swings below the plate top
        translate([sc_axA[0] - 3, -12, -1]) cube([13, 7.2, sc_base + 2]);
    }
}

// tension pin, as printed: lying flat, the pin along +X, 2.4 thick in Z; the
// ring to pull it out by. Print two, in a bright colour.
module sc_tension_pin() translate([0, 0, pin_t / 2]) {
    intersection() {
        union() {
            rotate([0, 90, 0]) cylinder(d = pin_d, h = pin_len - 0.6, $fn = 24);
            translate([pin_len - 0.6, 0, 0]) rotate([0, 90, 0]) cylinder(d1 = pin_d, d2 = pin_d - 1, h = 0.6, $fn = 24);
        }
        translate([-1, -5, -pin_t / 2]) cube([pin_len + 2, 10, pin_t]);
    }
    translate([-8, 0, -pin_t / 2]) difference() {
        union() { cylinder(d = 12, h = pin_t); translate([0, -2, 0]) cube([8, 4, pin_t]); }
        translate([0, 0, -1]) cylinder(d = 7, h = pin_t + 2);
    }
}
// the pins in place: A from behind the back support (+Y), B from outside the -X post (+X)
module sc_pin_a() translate([pinA[0], supA_b[0], pinA[1] - pin_t / 2]) rotate(90) sc_tension_pin();
module sc_pin_b() translate([-postx[1], pinB[0], pinB[1] - pin_t / 2]) sc_tension_pin();

// ==================================================================== mocks (preview only)
module sc_mock_servo() {
    // shaft on the origin, pointing +Z; body extends toward +X
    color("royalblue") translate([-sv_sh, -sv_W / 2, -sv_H]) {
        cube([sv_L, sv_W, sv_H]);
        translate([-(sv_tabL - sv_L) / 2, 0, sv_tab]) cube([sv_tabL, sv_W, sv_tabt]);
    }
    color("white") cylinder(d = 4.8, h = sv_spl);
}
// line between two tangent points, for the preview
module sc_line(p, q) color("yellow") hull() { translate(p) sphere(d = 0.4, $fn = 6); translate(q) sphere(d = 0.4, $fn = 6); }
module sc_mock() {
    color("silver") translate([0, 0, sc_zA]) rotate([0, -45, 0]) translate([-5, -5, -sc_tmir]) cube([10, 10, sc_tmir]);
    color("silver") translate([0, 0, sc_zB]) rotate([-135, 0, 0]) translate([-25, -5, -sc_tmir]) cube([50, 10, sc_tmir]);
    color("goldenrod") translate([sc_diode[0] - 3, 0, sc_zA]) rotate([0, 90, 0]) cylinder(d = 6, h = 10.5 + 3);
    color("red") { translate([sc_diode[1], 0, sc_zA]) rotate([0, 90, 0]) cylinder(d = 0.6, h = -sc_diode[1]);
                   translate([0, 0, sc_zA]) cylinder(d = 0.6, h = sc_zB - sc_zA);
                   translate([0, 0, sc_zB]) rotate([-90, 0, 0]) cylinder(d = 0.6, h = 30); }
    sv_place_a() sc_mock_servo();
    sv_place_b() sc_mock_servo();
    color("silver") {
        translate([sc_axA[0], supA_b[0] - 3, sc_axA[2]]) rotate([-90, 0, 0]) { cylinder(d = 3, h = 30); cylinder(d = 5.5, h = 3); }
        translate([-postx[1], sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) {
            cylinder(d = 3, h = rodB_l);
            translate([0, 0, 2 * postx[1]]) { cylinder(d = 7, h = 0.5); translate([0, 0, 0.5]) cylinder(d = 6.35, h = 4, $fn = 6); }
        }
    }
}

module sc_assembly(a = 0, b = 0) {
    color("dimgray") sc_frame();
    color("orange") translate([sc_axA[0], 0, sc_axA[2]]) rotate([0, -a, 0]) translate(-sc_axA) sc_rotor_a();
    color("orange") translate([0, sc_axB[1], sc_axB[2]]) rotate([b, 0, 0]) translate(-sc_axB) sc_rotor_b();
    color("tomato") { sv_place_a() sc_capstan(); sv_place_b() sc_capstan(); }
    sc_mock();
}
