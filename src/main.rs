pub mod calculate;

use std::fmt::format;
use eframe::egui;
use nalgebra::DMatrix;
use crate::calculate::*;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 720.0]),
        ..Default::default()
    };

    let res = camera_elevation(152.95, 86.421, -100.916, -83.977, 92.582, 1268.102, 732.181, 1455.027, 545.344, 22.606, 22.299);

    let photo_coordinates = DMatrix::from_row_slice(
        4,
        2,
        &[
            86.421, -83.977,
            -100.916, 92.582,
            -98.322, -89.161,
            78.812, 98.123
        ]
    );

    let ground_coordinates = DMatrix::from_row_slice(
        4,
        3,
        &[
            1268.102, 1455.027, 22.606,
            732.181, 545.344, 22.299,
            1454.553, 731.666, 22.649,
            545.245, 1268.232, 22.336
        ]
    );

    let ver = vertical_coordinate(&photo_coordinates, &ground_coordinates, res,152.95);

    let (equation, eq_kappa) = conformal_equation(&ver, &ground_coordinates);

    let rot = rotation_matrix(0.0, 0.0, eq_kappa);

    let rsq = rsq(&equation, &ground_coordinates, &rot, &res);

    let coord_delta = coord_delta(&ground_coordinates, &equation, res);

    let f_qsquared = f_qsquared(152.95, &coord_delta);

    let omega = build_row(&f_qsquared, &omega(&coord_delta, &rot), &rsq);
    let tetha = build_row(&f_qsquared, &tetha(&coord_delta, 0.0, 0.0, eq_kappa), &rsq);
    let kappa = build_row(&f_qsquared, &kappa(&rsq), &rsq);
    let X_L = build_row(&f_qsquared, &X_L(&rot, &rsq), &rsq);
    let Y_L = build_row(&f_qsquared, &Y_L(&rot, &rsq), &rsq);
    let Z_L = build_row(&f_qsquared, &Z_L(&rot, &rsq), &rsq);

    let B = design_matrix(&omega, &tetha, &kappa, &X_L, &Y_L, &Z_L);

    let epsilon = epsilon(&photo_coordinates, 0.0, 0.0, 152.95, &rsq);

    let delta_final = perform_least_square(&B, &epsilon);

    println!("{}", delta_final);

    eframe::run_ui_native("Space Resection", options, move |ui, _frame| {
        egui::CentralPanel::default().show(ui,|ui| {
            ui.label(format!("Camera Elevation (H) = {}", res.to_string()));
            ui.label(format!("Ground Elevation From Vertical Photo: {}", ver.to_string()));
            ui.label(format!("Conformal Equation: {} Kappa = {}", equation.to_string(),
                             eq_kappa.to_degrees().to_string()));
            ui.label(format!("Rotation Matrix: {}", rot));
            ui.label(format!("r s q commponent: {}", rsq));
            ui.label(format!("Coordinate delta: {}", coord_delta));
            ui.label(format!("B: {}", B));
            ui.label(format!("Epsilon: {}", epsilon))
        });
    })
}
