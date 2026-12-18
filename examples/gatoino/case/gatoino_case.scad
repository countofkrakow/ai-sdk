// Gatoino smart cat laser: flat tilting case
// ---------------------------------------------------------------------------
// One OpenSCAD file for every printed part. Pick a part on the command line:
//   openscad -D 'part="shell"' -o shell.stl gatoino_case.scad
// Parts: shell, floor, base, knob_d, knob_knurled, tilt_wheel, camera_bracket
// Previews only: assembly, cutaway, parts
//
// The toy lies flat on a base that can take suction cups in its corners. The
// body (shell + floor) hinges on the base along its front edge. A thumbwheel on
// the left side turns a nut on an M6 bolt whose head is captured in a slot in
// the base, so the body's back rises (0 to 35 degrees) and the laser and camera
// aim down at the floor in front of the toy.
//
// Body coordinates: X to your right, Y away from you (toward the cat),
// Z up. Z = 0 is the top copper of the Gatoino v4 hat; the hat's centre is at
// X = 0, Y = 0, its top edge (KiCad y = 27) at Y = +38.5. All sizes in mm.
//
// The original Gatoino laser cage (SmallBatchFactory) drops into the front
// right of the body unmodified, with its own mirrors, servos, gears, diode and
// its 84 x 42 x 2 mm acrylic window. Its files are not included here; they
// are licensed for private use only.
// ---------------------------------------------------------------------------

part = "assembly";
$fn = 48;
tilt = 18;              // assembly preview only: body tilt in degrees
eps = 0.01;

// ------------------------------------------------------------------ body box
wall      = 2.4;
skin      = 2.0;                    // top face thickness
in_x      = 76.25;                  // hat half width 75.25 + 1 mm
out_x     = in_x + wall;            // 78.65
y_bi      = -60.5;                  // back wall, inside (22 mm cable bay behind the hat)
y_bo      = y_bi - wall;
y_fi      = 99.3;                   // front wall, inside
y_fo      = y_fi + wall;            // 101.7
z_top     = 23.5;                   // top face; clears servo plugs on the hat
z_top_in  = z_top - skin;           // 21.5
floor_t   = 3.5;
z_bot     = -23;                    // bottom of the body
z_floor   = z_bot + floor_t;        // -19.5, top of the floor plate
r_out     = 6;                      // plan-view corner radius
fit       = 0.3;                    // clearance floor plate <-> walls

// ------------------------------------------------------------------ hat stack
hat_holes   = [[-71.75, 35], [71.75, 35], [-71.75, -35], [71.75, -35]];
glass_top   = 16.65;    // MSP4021: socket 8.5 + header 2.5 + PCB 1.6 + tape 0.5 + LCD/touch 3.55
glass_gap   = 0.8;      // air between bezel and touch panel
win_c       = [-13.13, 4.37];        // centre of the active area
win         = [86, 58];              // visible opening (active area 83.52 x 55.68)
enc_c       = [64.19, 4.37];         // EC11 shaft
usbc_c      = [-19.5, 1.6];          // J2: Y, Z centre on the right wall
a7z         = [3.25, -38.7, 68.25, -8.7];   // Cubie A7Z outline under the hat

// ------------------------------------------------------------------ laser cage
// The original cage in its own coordinates: frame x -42.25..42.25,
// y -45..5 (exit side +y), z 0..28.5. Large mirror pivots along x at
// y 0, z 24.5; small mirror along y at x 0.5, z 12.
cage_off  = [33.5, 85, -17];         // cage origin in body coordinates
cage_pad  = 2.5;                     // cage sits 2.5 mm above the floor (gears dip below its frame)
function C(p) = [p[0] + cage_off[0], p[1] + cage_off[1]];

// acrylic window, original size 84 x 42 x 2
acr       = [84, 42, 2];
acr_x0    = cage_off[0] - acr[0] / 2;          // -8.5
acr_y     = [y_fi - 2.3, y_fi];                // slot 2.3 deep against the front wall
beam_win  = [0, -7, 68, 19];                   // opening in the front wall: x0 z0 x1 z1

// ------------------------------------------------------------------ camera
cam_lens  = [-30, 0.5];             // X, Z of the lens centre
cam_board = 32;                     // common 32 x 32 mm USB camera module (38 x 38 boards fit too)
cam_holes = [28];                   // M2 hole squares; 28 mm suits 32 x 32 boards and most 38 x 38 boards
cam_holder= 17;                     // square hole for the M12 lens holder
cam_lens_d= 15;                     // hole for the M12 lens barrel
camb_x    = [-50, -10];             // bracket plate width
camb_y    = [92.8, 95.3];           // bracket plate position (2.5 thick)
camb_z    = [z_floor, 18];

// ------------------------------------------------------------------ tilt
hinge_y   = y_fo + 5;               // hinge axis, just in front of the bottom front edge
hinge_z   = z_bot;
hinge_x   = 66;                     // body lugs at +/-[66, 70], base lugs at +/-[70.3, 74.3]
lug_t     = 4;
lug_r     = 4.5;
wheel_d   = 32;
wheel_t   = 8;
wheel_c   = [-out_x - 4 + wheel_d / 2, hinge_y - 32.4];  // rim sticks out 4 mm on the left
wheel_z   = [z_floor + 0.3, z_floor + 0.3 + wheel_t];   // -19.2 .. -11.2
base_t    = 15;
z_base    = z_bot - base_t;          // -38

// ------------------------------------------------------------------ helpers
module rrect(x0, y0, x1, y1, r) {
    r2 = min(r, (x1 - x0) / 2 - eps, (y1 - y0) / 2 - eps);
    hull() for (x = [x0 + r2, x1 - r2], y = [y0 + r2, y1 - r2]) translate([x, y]) circle(r = r2);
}
module box(p0, p1) { translate(p0) cube([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]); }
// horizontal hole along X with a 45 degree teardrop point, so it prints without
// support; up = +1 points the tip to +Z of the model, -1 to -Z
module teardrop_x(d, l, up = 1) {
    rotate([0, 90, 0]) linear_extrude(l, center = true) rotate(up > 0 ? 90 : -90) hull() {
        circle(d = d);
        translate([0, d / 2 * sqrt(2)]) square(0.01, center = true);
    }
}
module screw_pilot(h) cylinder(d = 2.6, h = h);   // M3 self-tapping into plastic

// ==================================================================== SHELL
module shell_outer() {
    hull() {
        translate([0, 0, z_bot]) linear_extrude(z_top - z_bot - 1.2) rrect(-out_x, y_bo, out_x, y_fo, r_out);
        translate([0, 0, z_top - 1.2]) linear_extrude(1.2) rrect(-out_x + 1.2, y_bo + 1.2, out_x - 1.2, y_fo - 1.2, r_out - 1.2);
    }
}
module shell_cavity() translate([0, 0, z_bot - 1]) linear_extrude(z_top_in - z_bot + 1) rrect(-in_x, y_bi, in_x, y_fi, r_out - wall);

rim_w = 2.5;
rim_z = glass_top + glass_gap;      // 17.45
module screen_rim() {
    translate([win_c[0], win_c[1], rim_z]) linear_extrude(z_top_in - rim_z + eps)
        rrect(-win[0] / 2 - rim_w, -win[1] / 2 - rim_w, win[0] / 2 + rim_w, win[1] / 2 + rim_w, 3);
}
module screen_window() {
    land = 0.8;
    d = z_top - rim_z - land;       // depth of the 45 degree chamfer
    translate([win_c[0], win_c[1], 0]) {
        translate([0, 0, rim_z - 1]) linear_extrude(land + 1 + eps) rrect(-win[0] / 2, -win[1] / 2, win[0] / 2, win[1] / 2, 1.5);
        hull() {
            translate([0, 0, rim_z + land]) linear_extrude(eps) rrect(-win[0] / 2, -win[1] / 2, win[0] / 2, win[1] / 2, 1.5);
            translate([0, 0, z_top + 0.5]) linear_extrude(eps)
                rrect(-win[0] / 2 - d - 0.5, -win[1] / 2 - d - 0.5, win[0] / 2 + d + 0.5, win[1] / 2 + d + 0.5, 1.5 + d);
        }
    }
}

knob_d    = 20;
well_d    = knob_d + 2;
well_z0   = 12;
module knob_well_body() translate([enc_c[0], enc_c[1], well_z0]) cylinder(d = well_d + 3.2, h = z_top_in - well_z0 + eps);
module knob_well_cut() {
    translate([enc_c[0], enc_c[1], well_z0 - 1]) cylinder(d = well_d, h = 40);
    translate([enc_c[0], enc_c[1], z_top - 0.8]) cylinder(d1 = well_d, d2 = well_d + 2, h = 0.8 + eps);
}

scr_pcb = [-69.25, -26.5, 38.79, 35.24];     // MSP402x PCB outline, X0 Y0 X1 Y1 (bottom at Z 11)
module hat_bosses() difference() {
    for (p = hat_holes) translate([p[0], p[1], 0]) cylinder(d = 6.5, h = z_top_in + eps);
    box([scr_pcb[0] - 0.6, scr_pcb[1] - 0.6, 10], [scr_pcb[2] + 0.6, scr_pcb[3] + 0.6, rim_z]);
}
module hat_boss_holes() for (p = hat_holes) translate([p[0], p[1], -1]) screw_pilot(10);

// pads that press the cage's two end blocks (tops at cage z 28.5) onto the floor pads
cage_block_top = cage_off[2] + 28.5;          // 11.5
module cage_clamps() for (sx = [-37.25, 37.25]) {
    p = C([sx, 0]);
    translate([p[0] - 3.5, p[1] - 3.5, cage_block_top + 0.2]) cube([7, 7, z_top_in - cage_block_top - 0.2 + eps]);
}

// shell <-> floor screws
floor_screws = [[-72.75, y_fi - 3.5], [72.75, y_fi - 5.8], [-72.75, y_bi + 3.5], [72.75, y_bi + 3.5]];
module floor_columns() for (p = floor_screws) translate([p[0], p[1], z_floor]) cylinder(d = 6.5, h = z_top_in - z_floor + eps);
module floor_column_holes() for (p = floor_screws) translate([p[0], p[1], z_floor - 1]) screw_pilot(14);

// acrylic window rails: the window slides in from below and stands on the floor
module acrylic_rails() {
    x0 = acr_x0 - 0.3; x1 = acr_x0 + acr[0] + 0.3;
    // left: side stop + lip behind the window
    box([x0 - 2.5, acr_y[0] - 2.5, z_floor], [x0, y_fi + eps, z_top_in + eps]);
    box([x0 - 2.5, acr_y[0] - 2.5, z_floor], [x0 + 1.5, acr_y[0], z_top_in + eps]);
    // right: wall is the side stop, lip behind
    box([x1 - 1.5, acr_y[0] - 2.5, z_floor], [in_x + eps, acr_y[0], z_top_in + eps]);
}
module acrylic_slot() {
    // groove in the top skin for the window's top edge (window is 42 tall: -19.5 .. 22.5)
    box([acr_x0 - 0.3, acr_y[0], z_floor - 1], [acr_x0 + acr[0] + 0.3, acr_y[1], z_floor + acr[1] + 0.3]);
}
module beam_window() {
    translate([0, y_fi - 1, 0]) rotate([-90, 0, 0]) linear_extrude(wall + 2)
        rrect(beam_win[0], -beam_win[3], beam_win[2], -beam_win[1], 3);     // 2D y becomes -Z
}

module camera_rails() {
    for (x = [camb_x[0] - 0.3 - 2.5, camb_x[1] + 0.3])
        box([x, camb_y[0] - 1.8, z_floor], [x + 2.5, camb_y[1] + 1.8, z_top_in + eps]);
    // lips that hold the plate's edges
    for (x = [[camb_x[0] - 2.8, camb_x[0] + 1.5], [camb_x[1] - 1.5, camb_x[1] + 2.8]]) {
        box([x[0], camb_y[0] - 1.8, z_floor], [x[1], camb_y[0] - 0.3, z_top_in + eps]);
        box([x[0], camb_y[1] + 0.3, z_floor], [x[1], camb_y[1] + 1.8, z_top_in + eps]);
    }
}
module camera_hole() {
    translate([cam_lens[0], y_fi - 1, cam_lens[1]]) rotate([-90, 0, 0]) cylinder(d = cam_lens_d, h = wall + 2);
    // flare outside so a wide lens doesn't see the wall
    translate([cam_lens[0], y_fo - 1.2, cam_lens[1]]) rotate([-90, 0, 0]) cylinder(d1 = cam_lens_d, d2 = cam_lens_d + 2.4, h = 1.2 + eps);
}

// thumbwheel: trapped between this column (above) and a ring on the floor (below)
module wheel_column() translate([wheel_c[0], wheel_c[1], wheel_z[1] + 0.3]) cylinder(d = 20, h = z_top_in - wheel_z[1] - 0.3 + eps);
module wheel_column_hole() translate([wheel_c[0], wheel_c[1], wheel_z[1]]) cylinder(d = 8, h = z_top_in - wheel_z[1] - 0.6);
module wheel_slot() {
    // opening in the left wall for the rim, plus room around the wheel inside
    translate([wheel_c[0], wheel_c[1], wheel_z[0] - 0.4]) cylinder(d = wheel_d + 2, h = wheel_t + 0.8);
}

// hinge lugs on the body: hang below the front edge, 45 degree top so they print
module body_lug_2d() {
    hull() {
        translate([y_fo - 1.5, hinge_z]) square([1.5, -13 - hinge_z]);
        translate([hinge_y, hinge_z]) circle(r = lug_r);
    }
}
module body_lugs() for (s = [-1, 1]) {
    translate([s > 0 ? hinge_x : -hinge_x - lug_t, 0, 0]) rotate([90, 0, 90]) linear_extrude(lug_t) body_lug_2d();
}
module body_lug_holes() for (s = [-1, 1]) translate([s * (hinge_x + lug_t / 2), hinge_y, hinge_z]) teardrop_x(2.6, lug_t + 2, -1);

usbc_w = [13.5, 8];
module usbc_cut() translate([in_x - 1, usbc_c[0] - usbc_w[0] / 2, usbc_c[1] - usbc_w[1] / 2])
    rotate([90, 0, 90]) linear_extrude(wall + 2) rrect(0, 0, usbc_w[0], usbc_w[1], 2);

module back_vents() for (x = [-52.5:7:52.5]) translate([x - 1.5, y_bo - 1, -13]) cube([3, wall + 2, 22]);
module top_vents() for (x = [-60:6:60]) translate([x - 1.25, -57.5, z_top_in - 1]) linear_extrude(skin + 2) rrect(0, 0, 2.5, 15, 1.2);

module logo() translate([-44, 72, z_top - 0.6]) linear_extrude(1)
    text("GATOINO", size = 7.5, font = "Liberation Sans:style=Bold", halign = "center", valign = "center", spacing = 1.25);

module shell() {
    difference() {
        union() {
            difference() { shell_outer(); shell_cavity(); }
            screen_rim();
            knob_well_body();
            hat_bosses();
            cage_clamps();
            floor_columns();
            acrylic_rails();
            camera_rails();
            wheel_column();
            body_lugs();
        }
        screen_window();
        knob_well_cut();
        hat_boss_holes();
        floor_column_holes();
        acrylic_slot();
        beam_window();
        camera_hole();
        wheel_slot();
        wheel_column_hole();
        body_lug_holes();
        usbc_cut();
        back_vents();
        top_vents();
        logo();
    }
}

// ==================================================================== FLOOR
// cage contact pads, in cage coordinates [x0, y0, x1, y1]
cage_pads = [[-41.5, -18, -36, 3], [-2, -1, 2, 3], [37.5, -12, 41.5, 3], [-30, -44.5, -20, -42.6], [10, -44.5, 20, -42.6], [-41.8, -40, -40.6, -24]];
// room for the gears that reach below the cage frame (small-mirror gear, upper servo gear)
gear_pocket = [-17, -37, 19, -2];
module cage_locators() {
    h = 4;
    p = cage_off; z0 = z_floor; z1 = z_floor + cage_pad + h;
    // left side
    box([p[0] - 42.25 - 0.4 - 2, p[1] - 42, z0], [p[0] - 42.25 - 0.4, p[1] + 3, z1]);
    // back, under the left part of the frame
    box([p[0] - 40, p[1] - 45 - 0.4 - 2, z0], [p[0] + 15, p[1] - 45 - 0.4, z1]);
}
module cage_pads_3d() for (q = cage_pads) {
    a = C([q[0], q[1]]); b = C([q[2], q[3]]);
    box([a[0], a[1], z_floor - eps], [b[0], b[1], z_floor + cage_pad]);
}
module floor_vents() {
    for (x = [8:6:62]) translate([x - 1.25, -35, z_bot - 1]) linear_extrude(floor_t + 2) rrect(0, 0, 2.5, 24, 1.2);
    for (x = [-60:6:60]) translate([x - 1.25, -57.5, z_bot - 1]) linear_extrude(floor_t + 2) rrect(0, 0, 2.5, 15, 1.2);
}
module tie_anchor(x, y) translate([x, y, z_floor]) difference() {
    translate([-4, -3, 0]) cube([8, 6, 5]);
    translate([-5, -1.5, 1.2]) cube([10, 3, 2]);
}
module floor_plate() {
    difference() {
        union() {
            translate([0, 0, z_bot]) linear_extrude(floor_t) rrect(-in_x + fit, y_bi + fit, in_x - fit, y_fi - fit, r_out - wall - fit);
            cage_pads_3d();
            cage_locators();
            // ring the thumbwheel sits on
            translate([wheel_c[0], wheel_c[1], z_floor - eps]) cylinder(d = 16, h = 0.3 + eps);
            tie_anchor(-40, 20); tie_anchor(-40, -20); tie_anchor(-20, 50);
        }
        let(a = C([gear_pocket[0], gear_pocket[1]]), b = C([gear_pocket[2], gear_pocket[3]]))
            box([a[0], a[1], z_bot + 1], [b[0], b[1], z_floor + eps]);
        translate([wheel_c[0], wheel_c[1], z_bot - 1]) cylinder(d = 7, h = 10);
        for (p = floor_screws) translate([p[0], p[1], z_bot - 1]) {
            cylinder(d = 3.4, h = 10);
            cylinder(d1 = 7.5, d2 = 3.4, h = 1 + 2.05);
        }
        floor_vents();
    }
}

// ==================================================================== BASE
rim = 14;
tilt_max = 35;                       // the bolt foot travel below is sized for this
// The bolt's hex head is trapped in a channel in the base. The bolt stays square
// to the body, so as the body tilts the head slides back along the channel and
// rocks. Its flats ride the channel walls, so the bolt can't turn and the wheel
// drives the nut.
// The channel is tall enough for a 4 mm bolt head or a 5 mm nut locked on a piece
// of threaded rod to rock to tilt_max.
ch_z      = [z_base + 1.5, z_base + 12];                      // channel, 3 mm roof under the body
foot_h    = hinge_z - (ch_z[0] + 2.5);                        // head centre below the hinge plane
foot_y0   = wheel_c[1];                                       // foot when flat
foot_y1   = hinge_y - ((hinge_y - wheel_c[1]) + foot_h * sin(tilt_max)) / cos(tilt_max);  // at tilt_max
module tslot_cut() {
    x = wheel_c[0]; y0 = foot_y1 - 6.5; y1 = foot_y0 + 6.5;
    box([x - 5.2, y0, ch_z[0]], [x + 5.2, y1, ch_z[1]]);              // channel for the head
    box([x - 3.4, y0 + 1, ch_z[1] - eps], [x + 3.4, y1 - 1, z_bot + 1]); // slot for the shank
    // drop-in hole for the head, behind the travel so the head can't come out
    translate([x, y0 - 5.6, ch_z[0]]) cylinder(d = 12.8, h = base_t);
    box([x - 5.2, y0 - 5.6, ch_z[0]], [x + 5.2, y0 + eps, ch_z[1]]);
}
// suction cups (M4 stud, 30-40 mm) or screw-in rubber feet; the front pair sits
// further in, clear of the tilt bolt channel
cup_in  = 20;
cup_pos = [[-(out_x - cup_in), y_bo + cup_in], [out_x - cup_in, y_bo + cup_in],
           [-40, y_fo - cup_in], [40, y_fo - cup_in]];
cup_plate = 3;                       // plastic under the nut: suits studs 6 mm and longer
module base_lug_2d() {
    hull() {
        translate([y_fo - 2, z_base]) square([2, base_t]);
        translate([hinge_y, hinge_z]) circle(r = lug_r);
        translate([hinge_y - lug_r, z_base]) square([2 * lug_r, eps]);
    }
}
module base() {
    difference() {
        union() {
            difference() {
                translate([0, 0, z_base]) linear_extrude(base_t) rrect(-out_x, y_bo, out_x, y_fo, r_out);
                translate([0, 0, z_base - 1]) linear_extrude(base_t + 2) rrect(-out_x + rim, y_bo + rim, out_x - rim, y_fo - rim, 4);
            }
            // corner pads for the cups, cross bars
            translate([0, 0, z_base]) linear_extrude(base_t) intersection() {
                rrect(-out_x, y_bo, out_x, y_fo, r_out);
                for (p = cup_pos) translate(p) rrect(-cup_in - 1, -cup_in - 1, cup_in + 1, cup_in + 1, 4);
            }
            translate([-out_x + 1, 18, z_base]) cube([2 * out_x - 2, 12, base_t]);
            translate([-6, y_bo + 1, z_base]) cube([12, y_fo - y_bo - 2, base_t]);
            // block around the bolt channel
            translate([0, 0, z_base]) linear_extrude(base_t)
                rrect(-out_x + 1, foot_y1 - 20, wheel_c[0] + 12, y_fo - rim + 2, 3);
            for (s = [-1, 1]) translate([s > 0 ? hinge_x + lug_t + 0.3 : -hinge_x - 2 * lug_t - 0.3, 0, 0])
                rotate([90, 0, 90]) linear_extrude(lug_t) base_lug_2d();
        }
        tslot_cut();
        // hinge: M3 screw through the base lug into the body lug
        for (s = [-1, 1]) translate([s * (hinge_x + 1.5 * lug_t + 0.3), hinge_y, hinge_z]) teardrop_x(3.3, lug_t + 2, 1);
        // room for the body lugs to turn
        for (s = [-1, 1]) translate([s * (hinge_x + lug_t / 2), hinge_y, hinge_z]) rotate([0, 90, 0])
            cylinder(r = 7, h = lug_t + 0.8, center = true);
        // M4 stud: 4 mm of plastic, nut pocket from the top
        // M4 stud through a 3 mm plate; round pocket above for a hex or knurled thumb nut
        for (p = cup_pos) translate([p[0], p[1], z_base - 1]) {
            cylinder(d = 4.5, h = base_t + 2);
            translate([0, 0, 1 + cup_plate]) cylinder(d = 16, h = base_t);
        }
    }
}

// ==================================================================== SMALL PARTS
// EC11 knob: sits in the well, bottom 14 mm above the hat, top 6 mm proud of the face
knob_z0 = 14; knob_h = z_top + 6 - knob_z0;      // 15.5
enc_tip = 20;                                    // shaft tip above the hat (EC11, 20 mm shaft)
module knob(shaft = "D") {
    bore_h = enc_tip + 0.3 - knob_z0;
    difference() {
        union() {
            cylinder(d = knob_d, h = knob_h - 1);
            translate([0, 0, knob_h - 1]) cylinder(d1 = knob_d, d2 = knob_d - 2, h = 1);
        }
        // grip flutes on the part above the face
        for (a = [0:360 / 24:359]) rotate(a) translate([knob_d / 2 + 0.6, 0, z_top - knob_z0 - 1]) cylinder(d = 2.2, h = 20, $fn = 16);
        // nut / bushing clearance
        translate([0, 0, -eps]) cylinder(d = 12, h = 1.5);
        // shaft
        translate([0, 0, -eps]) intersection() {
            cylinder(d = shaft == "D" ? 6.15 : 5.95, h = bore_h);
            if (shaft == "D") translate([-5, -3.1, 0]) cube([10, 3.1 + 1.55, bore_h]);   // flat at 4.65 from the far side
        }
        // pointer dimple
        translate([0, knob_d / 2 - 3.5, knob_h - 0.6]) cylinder(d = 2, h = 1);
    }
}

// thumbwheel with an M6 nut pressed in
module tilt_wheel() {
    difference() {
        cylinder(d = wheel_d, h = wheel_t);
        for (a = [0:360 / 30:359]) rotate(a) translate([wheel_d / 2 + 0.4, 0, -1]) cylinder(d = 2.4, h = wheel_t + 2, $fn = 12);
        translate([0, 0, -1]) cylinder(d = 6.6, h = wheel_t + 2);
        translate([0, 0, wheel_t - 5.4]) cylinder(d = 10.4 / cos(30), h = 6, $fn = 6);
        for (z = [-eps, wheel_t - 0.6]) translate([0, 0, z]) difference() {
            cylinder(d = wheel_d + 1, h = 0.6 + 2 * eps);
            cylinder(d1 = z < 0 ? wheel_d - 1.2 : wheel_d, d2 = z < 0 ? wheel_d : wheel_d - 1.2, h = 0.6 + 2 * eps);
        }
    }
}

// camera bracket: a 32 x 32 USB camera screws on from behind, slides into the rails
module camera_bracket() {
    w = camb_x[1] - camb_x[0]; h = camb_z[1] - camb_z[0]; t = camb_y[1] - camb_y[0];
    lx = cam_lens[0] - camb_x[0]; lz = cam_lens[1] - camb_z[0];
    difference() {
        union() {
            cube([w, h, t]);
            for (c = cam_holes, dx = [-1, 1], dz = [-1, 1]) translate([lx + dx * c / 2, lz + dz * c / 2, t - eps]) cylinder(d = 5, h = 2);
        }
        translate([lx - cam_holder / 2, lz - cam_holder / 2, -1]) cube([cam_holder, cam_holder, t + 2]);
        for (c = cam_holes, dx = [-1, 1], dz = [-1, 1]) translate([lx + dx * c / 2, lz + dz * c / 2, -1]) cylinder(d = 1.8, h = t + 4);
        // cable notch at the top
        translate([w / 2 - 6, h - 4, -1]) cube([12, 5, t + 2]);
    }
}

// ==================================================================== PREVIEW MOCKS
module mock_hat() {
    color("darkgreen") translate([-75.25, -38.5, -1.6]) cube([150.5, 77, 1.6]);
    color("red") translate([-69.25, -26.5, 11]) cube([108.04, 61.74, 1.6]);
    color("black") translate([-59.85, win_c[1] - 30.24, 12.6]) cube([93.87, 60.48, glass_top - 12.6]);
    color("dodgerblue") translate([win_c[0] - 41.76, win_c[1] - 27.84, glass_top]) cube([83.52, 55.68, 0.05]);
    color("royalblue") translate([a7z[0], a7z[1], -14.2]) cube([65, 30, 1.6]);
    color("silver") translate([enc_c[0], enc_c[1], 0]) { translate([-6, -6.7, 0]) cube([12, 13.4, 6.5]); cylinder(d = 7, h = 12); cylinder(d = 6, h = enc_tip); }
    color("dimgray") for (x = [-64.45, -54.65]) translate([x, -36.3, 2.5]) cube([7.6, 4.5, 15]);
}
module mock_cage() {
    // a simple stand-in for the original laser cage (not the original model)
    p = cage_off;
    color("gray", 0.85) {
        translate([p[0] - 42.25, p[1] - 5, p[2]]) cube([84.5, 10, 2]);
        translate([p[0] - 42.25, p[1] - 45, p[2]]) cube([2, 50, 2]);
        translate([p[0] - 42.25, p[1] - 45, p[2]]) cube([64, 3, 5]);
        for (sx = [-37.25, 37.25]) translate([p[0] + sx - 5, p[1] - 5, p[2]]) cube([10, 10, 28.5]);
        translate([p[0] - 4, p[1] - 32, p[2]]) cube([8, 20, 20]);
    }
    color("silver") translate([p[0] - 25, p[1] - 1, p[2] + 19]) rotate([45, 0, 0]) cube([50, 10, 0.8]);
    color("silver") translate([p[0] - 4.5, p[1] - 6, p[2] + 7]) rotate([0, -45, 0]) cube([10, 10, 0.8]);
    color("royalblue") { translate([p[0] - 34.4, p[1] - 44, p[2]]) cube([22.8, 16, 12.4]); translate([p[0] + 22, p[1] - 41, p[2]]) cube([16, 22.8, 12.4]); }
    color("lightgray") translate([p[0] + 9, p[1] - 24.1, p[2] + 6.2]) rotate([0, 90, 0]) cylinder(d = 20.7, h = 4);
    color("lightgray") translate([p[0] + 0.5, p[1] - 9, p[2] + 12]) rotate([90, 0, 0]) cylinder(d = 29.9, h = 4);
}
module mock_acrylic() color("lightcyan", 0.35) translate([acr_x0, acr_y[0] + 0.15, z_floor]) cube([acr[0], acr[2], acr[1]]);
module mock_camera() color("teal") translate([cam_lens[0], camb_y[0] - 2 - 1.6, cam_lens[1]]) {
    translate([-cam_board / 2, 0, -cam_board / 2]) cube([cam_board, 1.6, cam_board]);
    rotate([-90, 0, 0]) translate([0, 0, 1.6]) { translate([-7, -7, 0]) cube([14, 14, 6]); cylinder(d = 14, h = 9); }
}

module body_assembly(cut = false) {
    if (cut) difference() { shell(); translate([-100, -100, 18.5]) cube([200, 250, 20]); }
    else shell();
    color("gainsboro") floor_plate();
    mock_hat(); mock_cage(); mock_acrylic(); mock_camera();
    color("orange") translate([wheel_c[0], wheel_c[1], wheel_z[0]]) tilt_wheel();
    color("orange") translate([enc_c[0], enc_c[1], knob_z0]) knob("D");
    color("orange") translate([camb_x[0], camb_y[1], camb_z[0]]) rotate([90, 0, 0]) camera_bracket();
}
module assembly(cut = false) {
    color("slategray") base();
    // body rotates about the hinge axis: back up, front down
    translate([0, hinge_y, hinge_z]) rotate([-tilt, 0, 0]) translate([0, -hinge_y, -hinge_z]) body_assembly(cut);
    // bolt (stays in the base slot, tilts with the body)
    color("silver") translate([0, hinge_y, hinge_z]) rotate([-tilt, 0, 0]) translate([0, -hinge_y, -hinge_z])
        let(s = (ch_z[0] - hinge_z - (hinge_y - wheel_c[1]) * sin(tilt)) / cos(tilt))
            translate([wheel_c[0], wheel_c[1], hinge_z + s]) { cylinder(d = 6, h = 45); cylinder(d = 11, h = 4, $fn = 6); }
}

// ==================================================================== PRINT ORIENTATION
module print_shell() translate([0, 0, z_top]) mirror([0, 0, 1]) shell();      // top face on the bed
module print_floor() translate([0, 0, -z_bot]) floor_plate();
module print_base() translate([0, 0, -z_base]) base();
module print_knob(s) translate([0, 0, knob_h]) mirror([0, 0, 1]) knob(s);       // top face on the bed

if (part == "shell") print_shell();
else if (part == "floor") print_floor();
else if (part == "base") print_base();
else if (part == "knob_d") print_knob("D");
else if (part == "knob_knurled") print_knob("K");
else if (part == "tilt_wheel") tilt_wheel();
else if (part == "camera_bracket") camera_bracket();
else if (part == "body") body_assembly();
else if (part == "assembly") assembly();
else if (part == "cutaway") assembly(cut = true);
else if (part == "parts") {
    // every printed part, laid out in its print orientation
    color("steelblue") translate([-85, 0, 0]) print_shell();
    color("gainsboro") translate([85, 0, 0]) print_floor();
    color("slategray") translate([255, 0, 0]) print_base();
    color("orange") {
        translate([-150, -110, 0]) print_knob("D");
        translate([-120, -110, 0]) print_knob("K");
        translate([-80, -110, 0]) tilt_wheel();
        translate([-50, -130, 0]) camera_bracket();
    }
}
