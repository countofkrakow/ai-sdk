// Gatoino laser scanner: a two-mirror beam steerer, drawn from scratch
// ---------------------------------------------------------------------------
// Library file: gatoino_case.scad includes it and exports its parts.
//
// It takes the same bought parts as the original Gatoino gimbal: a bare 6 mm
// 5 V laser diode, a 10 x 10 mm and a 50 x 10 mm mirror, two 9 g servos, one
// M3 x 25 and two M3 x 10 screws, plus one more M3 x 10 for the diode clamp and
// four M3 x 8 countersunk screws that hold it to the case floor.
//
// How it steers: the diode shines along X onto the small mirror, which folds
// the beam straight up. The small mirror turns about Y, so the rising beam
// leans left or right. The long mirror above folds it forward out of the
// case and turns about X to aim it up or down. Each mirror is driven by its
// servo through a 14:35 gear pair, so one servo degree moves the beam about
// 0.8 degrees (a mirror doubles its own turn).
//
// Scanner coordinates: Z = 0 is the bottom of the frame, the beam leaves along
// +Y. Servos sit on +X here; the case uses it mirrored (servos on the left).
// ---------------------------------------------------------------------------

// ------------------------------------------------------------------ gears
sc_m    = 0.7;                       // module
sc_zs   = 14;                        // servo gear teeth
sc_zr   = 35;                        // mirror gear teeth (only a sector is cut)
sc_pa   = 20;                        // pressure angle
sc_bl   = 0.12;                      // backlash (mm, at the pitch circle)
sc_gt   = 4.5;                       // gear thickness
sc_cd   = sc_m * (sc_zs + sc_zr) / 2;          // centre distance 17.15
sc_sectA = 36;                       // half angle of the small mirror's gear sector
sc_sectB = 22;                       // half angle of the long mirror's gear sector: 5 teeth, mirror +/-24 deg

// ------------------------------------------------------------------ optics
sc_zA   = 16;                        // small mirror centre height
sc_zB   = 29;                        // long mirror centre height = beam exit height
sc_off  = 3.5;                       // axle sits this far behind each mirror face
sc_tmir = 1.0;                       // mirror thickness (glass); seat is this far behind the face
sc_axA  = [sc_off / sqrt(2), 0, sc_zA - sc_off / sqrt(2)];     // small mirror axle (along Y)
sc_axB  = [0, -sc_off / sqrt(2), sc_zB + sc_off / sqrt(2)];    // long mirror axle (along X)

// ------------------------------------------------------------------ 9 g servo (SG90 / MG90S)
sv_L    = 22.8;   sv_W = 12.2;   sv_H = 22.7;    // body: length, width, height to the top face
sv_tab  = 15.9;                                  // bottom of the mounting tabs above the servo bottom
sv_tabt = 2.5;    sv_tabL = 32.2;  sv_holes = 27.8;
sv_sh   = 5.9;                                   // shaft centre from the near end of the body
sv_spl  = 4.0;                                   // spline height above the top face
sv_spd  = 4.7;                                   // bore for the spline (push fit)

// servo A (small mirror): shaft along +Y beside the small mirror axle
svA_sh  = [sc_axA[0] + sc_cd, sc_axA[2]];        // X, Z of the shaft
svA_top = -10.7;                                 // Y of the servo's top face
// servo B (long mirror): shaft along -X behind the long mirror axle
svB_sh  = [sc_axB[1] - sc_cd, sc_axB[2]];        // Y, Z of the shaft
svB_top = 30.7;                                  // X of the servo's top face

// ------------------------------------------------------------------ frame
sc_base = 3;                                     // base plate thickness
sc_plate = [-34, -44, 44, 9];                    // base plate outline X0 Y0 X1 Y1
sc_holes = [[-30, 5], [42, 5], [-30, -40], [42, -40]];   // M3 from below, through the case floor
sc_postx = 30.6;                                 // inner faces of the long mirror posts
sc_diode = [-23, -8];                            // diode clamp X range; the diode points +X
sc_dd   = 6.1;                                   // diode bore

// ==================================================================== gears
function sc_inv(a) = tan(a) - a * PI / 180;                     // involute function, radians
function sc_pol(r, a) = [r * cos(a), r * sin(a)];
// one tooth, centred on angle 0, as a list of points from root to tip to root
function sc_tooth(m, z, pa, bl) =
    let(rp = m * z / 2, rb = rp * cos(pa), ra = rp + m, rf = rp - 1.3 * m,
        half = 90 / z - (bl / 2) / rp * 180 / PI,                    // half tooth angle at the pitch circle
        r0 = max(rf, rb),
        steps = 8,
        flank = [for (i = [0:steps]) let(r = r0 + (ra - r0) * i / steps,
                     a = half + (sc_inv(pa) - sc_inv(acos(min(1, rb / r)))) * 180 / PI) [r, a]])
    concat([sc_pol(rf, -flank[0][1])],
           [for (p = flank) sc_pol(p[0], -p[1])],
           [for (i = [steps:-1:0]) sc_pol(flank[i][0], flank[i][1])],
           [sc_pol(rf, flank[0][1])]);
// gear outline; teeth only where their centre angle is within [a0, a1]
module sc_gear2d(m, z, a0 = -180, a1 = 180, pa = sc_pa, bl = sc_bl) {
    rf = m * z / 2 - 1.3 * m;
    for (k = [0:z - 1]) let(a = k * 360 / z, aa = a > 180 ? a - 360 : a)
        if (aa >= a0 - eps && aa <= a1 + eps) rotate(aa) polygon(sc_tooth(m, z, pa, bl));
    if (a1 - a0 >= 359) circle(r = rf + 0.01, $fn = 4 * z);
    else polygon(concat([[0, 0]], [for (a = [a0 - 180 / z:2:a1 + 180 / z]) sc_pol(rf + 0.01, a)],
                        [sc_pol(rf + 0.01, a1 + 180 / z)]));
}

// servo gear: pushes onto the spline, the servo's own horn screw holds it
module sc_servo_gear() {
    difference() {
        linear_extrude(sc_gt) sc_gear2d(sc_m, sc_zs);
        translate([0, 0, -eps]) cylinder(d = sv_spd, h = 3.5);
        cylinder(d = 2.3, h = 20, center = true);
        translate([0, 0, sc_gt - 1.2]) cylinder(d = 4.4, h = 2);
    }
}

// ==================================================================== mirror rotors
// small mirror rotor: mirror seat, axle bore along Y, gear sector toward +X
module sc_rotor_a() {
    n = [-1, 0, 1] / sqrt(2);                    // mirror normal at rest
    difference() {
        union() {
            // paddle behind the mirror: rotate so the paddle's local Z is the mirror normal
            translate([0, 0, sc_zA]) rotate([0, -45, 0]) translate([0, 0, -sc_tmir])
                translate([-5.5, -5.5, -(sc_off + 2.8 - sc_tmir)]) cube([11, 11, sc_off + 2.8 - sc_tmir]);
            // front hub and the gear sector at the back
            translate([sc_axA[0], 5.5 - eps, sc_axA[2]]) rotate([-90, 0, 0]) cylinder(d = 6.5, h = 0.8);
            // web disc under the paddle (so the part prints sector-down without support) and the sector
            translate([sc_axA[0], -5.5 + eps, sc_axA[2]]) rotate([90, 0, 0]) {
                cylinder(r = 7, h = sc_gt);
                linear_extrude(sc_gt) sc_gear2d(sc_m, sc_zr, -sc_sectA, sc_sectA);
            }
        }
        translate([sc_axA[0], 0, sc_axA[2]]) rotate([90, 0, 0]) cylinder(d = 3.3, h = 40, center = true);
        // keep the mirror face clear
        translate([0, 0, sc_zA]) rotate([0, -45, 0]) translate([-8, -5.6, -sc_tmir]) cube([16, 11.2, 10]);
    }
}

// long mirror rotor: mirror seat, axle along X, gear sector at +X toward the servo (-Y)
module sc_rotor_b() {
    difference() {
        union() {
            translate([0, 0, sc_zB]) rotate([-135, 0, 0]) translate([0, 0, -sc_tmir])
                translate([-25.5, -5.5, -(sc_off + 2.8 - sc_tmir)]) cube([51, 11, sc_off + 2.8 - sc_tmir]);
            // end hubs
            for (s = [-1, 1]) translate([s > 0 ? 25.5 - eps : -30.2, sc_axB[1], sc_axB[2]])
                rotate([0, 90, 0]) cylinder(r = s > 0 ? 7 : 3.5, h = 4.7 + eps);   // +X end: web disc to print on
            // gear sector, its teeth facing the servo gear (-Y)
            translate([25.7, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) rotate([0, 0, 90])
                linear_extrude(sc_gt) rotate(180) sc_gear2d(sc_m, sc_zr, -sc_sectB, sc_sectB);
        }
        translate([0, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) cylinder(d = 3.3, h = 80, center = true);
        translate([0, 0, sc_zB]) rotate([-135, 0, 0]) translate([-25.6, -8, -sc_tmir]) cube([51.2, 16, 10]);
    }
}

// ==================================================================== frame
module sc_servo_cut(L, W) square([L + 0.6, W + 0.6], center = true);
module sc_frame() {
    sp = sc_plate;
    difference() {
        union() {
            // base plate
            translate([0, 0, 0]) linear_extrude(sc_base) hull()
                for (x = [sp[0] + 3, sp[2] - 3], y = [sp[1] + 3, sp[3] - 3]) translate([x, y]) circle(r = 3);
            // small mirror supports: back (clearance) and front (the screw threads in)
            for (y = [[6.7, 9.7], [-13.6, -10.6]])
                translate([sc_axA[0] - 4.5, y[0], 0]) cube([9, y[1] - y[0], sc_axA[2]]);
            for (y = [[6.7, 9.7], [-13.6, -10.6]])
                translate([sc_axA[0], y[0], sc_axA[2]]) rotate([-90, 0, 0]) cylinder(r = 4.5, h = y[1] - y[0]);
            // long mirror posts
            for (s = [-1, 1]) {
                x0 = s > 0 ? sc_postx : -sc_postx - 3;
                translate([x0, sc_axB[1] - 4.5, 0]) cube([3, 9, sc_axB[2]]);
                translate([x0, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) cylinder(r = 4.5, h = 3);
            }
            // diode clamp
            translate([sc_diode[0], -6, 0]) cube([sc_diode[1] - sc_diode[0], 12, sc_zA + 7]);
            // servo A wall (XZ plane, tabs rest on its +Y face)
            let(t = svA_top - (sv_H - sv_tab))
                translate([svA_sh[0] - sv_sh - sv_L / 2 + sv_L / 2 - (sv_tabL - sv_L) / 2 - 1, t - 3, 0])
                    cube([sv_tabL + 2, 3, svA_sh[1] + sv_W / 2 + 3.4]);
            // servo B wall (YZ plane), held up by two columns
            let(t = svB_top + (sv_H - sv_tab)) {
                translate([t, svB_sh[0] + sv_sh - sv_L - (sv_tabL - sv_L) / 2 - 1.6, svB_sh[1] - sv_W / 2 - 3.4])
                    cube([3, sv_tabL + 3.2, sv_W + 6.8]);
                for (y = [svB_sh[0] + sv_sh - sv_L - (sv_tabL - sv_L) / 2 - 1.6, svB_sh[0] + sv_sh + (sv_tabL - sv_L) / 2 - 2.4])
                    translate([t, y, 0]) cube([3, 4, svB_sh[1]]);
            }
            // bosses for the mounting screws
            for (p = sc_holes) translate([p[0], p[1], 0]) cylinder(d = 7, h = sc_base + 2);
        }
        // small mirror axle: the M3 x 25 goes in from the back (clearance) and threads into
        // the front support, so its head stays clear of the window in front
        translate([sc_axA[0], 3, sc_axA[2]]) rotate([-90, 0, 0]) cylinder(d = 2.6, h = 10);
        translate([sc_axA[0], -18, sc_axA[2]]) rotate([-90, 0, 0]) cylinder(d = 3.3, h = 10);
        // long mirror pivots: M3 x 10 thread into the posts
        translate([0, sc_axB[1], sc_axB[2]]) rotate([0, 90, 0]) cylinder(d = 2.6, h = 2 * sc_postx + 10, center = true);
        // diode bore, slit and clamp screw
        translate([sc_diode[0] - 1, 0, sc_zA]) rotate([0, 90, 0]) cylinder(d = sc_dd, h = sc_diode[1] - sc_diode[0] + 2);
        translate([sc_diode[0] + 2, -0.5, sc_zA]) cube([sc_diode[1] - sc_diode[0] - 4, 1, 10]);
        translate([(sc_diode[0] + sc_diode[1]) / 2, 0, sc_zA + 5]) rotate([90, 0, 0]) {
            cylinder(d = 3.3, h = 7);
            translate([0, 0, -7]) cylinder(d = 2.6, h = 7);
            translate([0, 0, 4]) cylinder(d = 6, h = 5);
        }
        // servo A: body cut-out and tab screw pilots
        let(t = svA_top - (sv_H - sv_tab), cx = svA_sh[0] - sv_sh + sv_L / 2) {
            translate([cx, t + 1, svA_sh[1]]) rotate([90, 0, 0]) linear_extrude(5) sc_servo_cut(sv_L, sv_W);
            for (s = [-1, 1]) translate([cx + s * sv_holes / 2, t + 1, svA_sh[1]]) rotate([90, 0, 0]) cylinder(d = 1.8, h = 5);
        }
        // servo B
        let(t = svB_top + (sv_H - sv_tab), cy = svB_sh[0] + sv_sh - sv_L / 2) {
            translate([t - 1, cy, svB_sh[1]]) rotate([0, 90, 0]) linear_extrude(5) rotate(90) sc_servo_cut(sv_L, sv_W);
            for (s = [-1, 1]) translate([t - 1, cy + s * sv_holes / 2, svB_sh[1]]) rotate([0, 90, 0]) cylinder(d = 1.8, h = 5);
        }
        // mounting screw pilots from below
        for (p = sc_holes) translate([p[0], p[1], -1]) cylinder(d = 2.6, h = 9);
        // slot for the small mirror's gear sector, which swings below the plate top at full travel
        translate([sc_axA[0] - 1, -10.6, -1]) cube([16, 5.7, sc_base + 2]);
    }
}

// ==================================================================== mocks (preview only)
module sc_mock_servo() {
    // shaft on the origin, pointing +Z; body extends toward +X
    color("royalblue") translate([-sv_sh, -sv_W / 2, -sv_H]) {
        cube([sv_L, sv_W, sv_H]);
        translate([-(sv_tabL - sv_L) / 2, 0, sv_tab]) cube([sv_tabL, sv_W, sv_tabt]);
    }
    color("white") cylinder(d = 4.8, h = sv_spl);
}
module sc_mock() {
    // mirrors, diode and servos in place, beam at rest
    color("silver") translate([0, 0, sc_zA]) rotate([0, -45, 0]) translate([-5, -5, -sc_tmir]) cube([10, 10, sc_tmir]);
    color("silver") translate([0, 0, sc_zB]) rotate([-135, 0, 0]) translate([-25, -5, -sc_tmir]) cube([50, 10, sc_tmir]);
    color("goldenrod") translate([sc_diode[0] - 3, 0, sc_zA]) rotate([0, 90, 0]) cylinder(d = 6, h = 10.5 + 3);
    color("red") { translate([sc_diode[1], 0, sc_zA]) rotate([0, 90, 0]) cylinder(d = 0.6, h = -sc_diode[1]);
                   translate([0, 0, sc_zA]) cylinder(d = 0.6, h = sc_zB - sc_zA);
                   translate([0, 0, sc_zB]) rotate([-90, 0, 0]) cylinder(d = 0.6, h = 30); }
    // servo A: shaft along +Y
    translate([svA_sh[0], svA_top, svA_sh[1]]) rotate([-90, 0, 0]) rotate([0, 0, 0]) sc_mock_servo();
    // servo B: shaft along -X, body toward -Y
    translate([svB_top, svB_sh[0], svB_sh[1]]) rotate([0, -90, 0]) rotate([0, 0, -90]) sc_mock_servo();
}

module sc_assembly() {
    color("dimgray") sc_frame();
    color("orange") sc_rotor_a();
    color("orange") sc_rotor_b();
    color("tomato") translate([svA_sh[0], svA_top + 0.5, svA_sh[1]]) rotate([-90, 0, 0]) rotate(180 / sc_zs) sc_servo_gear();
    color("tomato") translate([svB_top - 0.5, svB_sh[0], svB_sh[1]]) rotate([0, -90, 0]) sc_servo_gear();
    sc_mock();
}
