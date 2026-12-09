use std::ops::Neg;
use nalgebra::{stack, DMatrix, DVector, Matrix2, Matrix3, RowVector3, Vector2};

// Calculate H (camera elevation) : f•d_ground/d_photo + Z
pub fn camera_elevation(f: f64,
                        xa: f64, xb: f64, ya: f64, yb: f64,
                        Xa: f64, Xb: f64, Ya: f64, Yb: f64,
                        Za: f64, Zb: f64) -> f64 {
    let d_photo = (f64::powf(xa - xb, 2.0) + f64::powf(ya - yb, 2.0)).sqrt();
    let d_ground = (f64::powf(Xa - Xb, 2.0) + f64::powf(Ya - Yb, 2.0)).sqrt();
    let z_avg = (Za + Zb) / 2.0;

    (f * d_ground) / d_photo + z_avg
}

// Calculate ground coordinate from vertical photo
pub fn vertical_coordinate(photo_coord: &DMatrix<f64>, ground_coord: &DMatrix<f64>, cam_elev: f64, f: f64) -> DMatrix<f64> {
    // Calculate scales from ground coordinates (h - Hi / f)
    let scale = ground_coord.column(2).map(|Z| (cam_elev - Z) / f);
    let S = DMatrix::from_diagonal(&scale); // Build diagonal matrix of scales

    S * photo_coord
}

// Calculate 2D conformal transformation equation
pub fn conformal_equation(vert_coord: &DMatrix<f64>, ground_coord: &DMatrix<f64>) -> (DVector<f64>, f64) {
    let negation_matrix = Matrix2::new(
        1.0, 0.0,
        0.0, -1.0
    );
    let permutation_matrix = Matrix2::new(
        0.0, 1.0,
        1.0, 0.0
    );

    let mut A = DMatrix::<f64>::zeros(2 * vert_coord.nrows(), 4);

    for i in 0..vert_coord.nrows() {
        A.view_mut((2 * i, 0), (1, 4))
            .copy_from(&(vert_coord * negation_matrix).row(i)
                .insert_column(2, 1.0)
                .insert_column(3, 0.0)
        );
        A.view_mut((2 * i + 1, 0), (1, 4))
            .copy_from(&(vert_coord * permutation_matrix).row(i)
                .insert_column(2, 0.0)
                .insert_column(3, 1.0)
            );
    }

    let L = DVector::from_column_slice(
        ground_coord.clone().remove_column(2).transpose().as_slice()
    );

    let X = (A.transpose() * &A).try_inverse()
        .expect("Matrix A^T • A singular.")
    * A.transpose()
    * &L;

    let kappa = X[1].atan2(X[0]);

    (X, kappa)
}

pub fn rotation_matrix(omega: f64, tetha: f64, kappa: f64) -> Matrix3<f64> {
    Matrix3::new(
        f64::cos(tetha) * f64::cos(kappa),
        f64::sin(omega) * f64::sin(tetha) * f64::cos(kappa) + f64::cos(omega) * f64::sin(kappa),
        -f64::cos(omega) * f64::sin(tetha) * f64::cos(kappa) + f64::sin(omega) * f64::sin(kappa),
        -f64::cos(tetha) * f64::sin(kappa),
        f64::sin(omega) * f64::sin(tetha) * f64::sin(kappa) + f64::cos(omega) * f64::cos(kappa),
        f64::cos(omega) * f64::sin(tetha) * f64::sin(kappa) +  f64::sin(omega) * f64::cos(kappa),
        f64::sin(tetha),
        f64::sin(omega) * f64::cos(tetha),
        f64::cos(omega) * f64::cos(tetha)
    )
}

pub fn rsq(equ: &DVector<f64>, ground_coord: &DMatrix<f64>,
           rot: &Matrix3<f64>, H: &f64) -> DMatrix<f64> {
    let mut rsq: DMatrix<f64> = DMatrix::zeros(ground_coord.nrows(), ground_coord.ncols());

    for i in 0..ground_coord.nrows() {
        let r = rot[(0, 0)] * (ground_coord[(i, 0)] - equ[2]) +
            rot[(0, 1)] * (ground_coord[(i, 1)] - equ[3]) +
            rot[(0, 2)] * (ground_coord[(i, 2)] - H);

        let s = rot[(1, 0)] * (ground_coord[(i, 0)] - equ[2]) +
            rot[(1, 1)] * (ground_coord[(i, 1)] - equ[3]) +
            rot[(1, 2)] * (ground_coord[(i, 2)] - H);

        let q =  rot[(2, 0)] * (ground_coord[(i, 0)] - equ[2]) +
            rot[(2, 1)] * (ground_coord[(i, 1)] - equ[3]) +
            rot[(2, 2)] * (ground_coord[(i, 2)] - H);

        rsq.view_mut((i, 0), (1, 3))
            .copy_from(&RowVector3::new(r, s, q));
    }

    rsq
}

pub fn coord_delta(ground_coord: &DMatrix<f64>, equ: &DVector<f64>, H: f64) -> DMatrix<f64> {
    let mut l: DMatrix<f64> = DMatrix::zeros(ground_coord.nrows(), ground_coord.ncols());

    l.column_mut(0).fill(equ[2]); // Fill entire row with Xl
    l.column_mut(1).fill(equ[3]);
    l.column_mut(2).fill(H);

    ground_coord - l
}

pub fn f_qsquared(f: f64, rsq: &DMatrix<f64>) -> DVector<f64>{
    rsq.column(2).map(|x| f / x.powf(2.0))
}

pub fn build_row(f_qsquared: &DVector<f64>, rsq_prime: &(DVector<f64>, DVector<f64>, DVector<f64>),
                 rsq: &DMatrix<f64>) -> DMatrix<f64> {
    let mut res: DMatrix<f64> = DMatrix::zeros(f_qsquared.nrows() * 2, 1);

    let b1j = &f_qsquared.component_mul(&(rsq.column(0).component_mul(&rsq_prime.2) -
        rsq.column(2).component_mul(&rsq_prime.0)));
    let b2j = &f_qsquared.component_mul(&(rsq.column(1).component_mul(&rsq_prime.2) -
        rsq.column(2).component_mul(&rsq_prime.1)));

    for i in 0..f_qsquared.nrows() {
        res.view_mut((i * 2, 0), (2, 1))
            .copy_from(&Vector2::new(b1j[i], b2j[i]));
    }

    res
}

pub fn omega(coord_delta: &DMatrix<f64>, rot: &Matrix3<f64>)
             -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let r_prime = -rot[(0, 2)] * coord_delta.column(1) +
        rot[(0, 1)] * coord_delta.column(2);
    let s_prime = -rot[(1, 2)] * coord_delta.column(1) +
        rot[(1, 1)] * coord_delta.column(2);
    let q_prime = -rot[(2, 2)] * coord_delta.column(1) +
        rot[(2, 1)] * coord_delta.column(2);

    (r_prime, s_prime, q_prime)
}

pub fn tetha(coord_delta: &DMatrix<f64>, omega: f64, tetha: f64, kappa: f64)
    -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let r_prime = -f64::sin(tetha) * f64::cos(kappa) * coord_delta.column(0)
        + f64::sin(omega) * f64::cos(tetha) * f64::cos(kappa) * coord_delta.column(1)
        - f64::cos(omega) * f64::cos(tetha) * f64::cos(kappa) * coord_delta.column(2);
    let s_prime = f64::sin(tetha) * f64::sin(kappa) * coord_delta.column(0)
        - f64::sin(omega) * f64::cos(tetha) * f64::sin(kappa) * coord_delta.column(1)
        + f64::cos(omega) * f64::cos(tetha) * f64::sin(kappa) * coord_delta.column(2);
    let q_prime = f64::cos(tetha) * coord_delta.column(0)
        + f64::sin(omega) * f64::sin(tetha) * coord_delta.column(1)
        - f64::cos(omega) * f64::sin(tetha) * coord_delta.column(2);

    (r_prime, s_prime, q_prime)
}

pub fn kappa(rsq: &DMatrix<f64>) -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let r_prime = <DVector<f64>>::from(rsq.column(1));
    let s_prime = <DVector<f64>>::from(-rsq.column(0));
    let q_prime = DVector::from_element(rsq.nrows(), 0.0);

    (r_prime, s_prime, q_prime)
}

pub fn X_L(rot: &Matrix3<f64>, rsq: &DMatrix<f64>) -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let r_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(0,0)]);
    let s_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(1,0)]);
    let q_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(2,0)]);

    (r_prime, s_prime, q_prime)
}

pub fn Y_L(rot: &Matrix3<f64>, rsq: &DMatrix<f64>) -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let r_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(0,1)]);
    let s_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(1,1)]);
    let q_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(2,1)]);

    (r_prime, s_prime, q_prime)
}

pub fn Z_L(rot: &Matrix3<f64>, rsq: &DMatrix<f64>) -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let r_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(0,2)]);
    let s_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(1,2)]);
    let q_prime = <DVector<f64>>::from_element(rsq.nrows(), rot[(2,2)]);

    (r_prime, s_prime, q_prime)
}

pub fn design_matrix(omega: &DMatrix<f64>, tetha: &DMatrix<f64>, kappa: &DMatrix<f64>,
                     X_L: &DMatrix<f64>, Y_L: &DMatrix<f64>, Z_L: &DMatrix<f64>) -> DMatrix<f64> {
    stack![omega, tetha, kappa, X_L.neg(), Y_L.neg(), Z_L.neg()]
}

pub fn epsilon(photo_coor: &DMatrix<f64>, x0: f64, y0: f64, f: f64, rsq: &DMatrix<f64>)
    -> DMatrix<f64> {
    let mut epsilon = DMatrix::zeros(photo_coor.nrows() * 2, 1);

    let s_J = rsq.column(0).component_div(&rsq.column(2)) * f;
    let s_K = rsq.column(1).component_div(&rsq.column(2)) * f;

    let J = photo_coor.column(0).add_scalar(-x0) + &s_J;
    let K = photo_coor.column(1).add_scalar(-y0) + &s_K;

    for i in 0..photo_coor.nrows() {
        epsilon.view_mut((i * 2, 0), (2, 1))
            .copy_from(&Vector2::new(J[i], K[i]));
    }

    epsilon
}

pub fn perform_least_square(B: &DMatrix<f64>, epsilon: &DMatrix<f64>) -> DMatrix<f64> {
    (B.transpose() * B).try_inverse()
        .expect("Matrix B^T • B singular.")
        * B.transpose()
        * epsilon
}