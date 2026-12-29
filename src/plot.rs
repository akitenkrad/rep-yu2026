use std::path::Path;

use plotters::prelude::*;

#[derive(Debug, Clone)]
pub struct PlotPoint {
    pub label: String,
    pub estimate: f64,
    pub lower: f64,
    pub upper: f64,
    pub paper: Option<f64>,
}

pub fn write_comparison_svg(path: &Path, points: &[PlotPoint]) -> anyhow::Result<()> {
    let label_width = points
        .iter()
        .map(|point| point.label.chars().count() as u32 * 8 + 24)
        .max()
        .unwrap_or(110)
        .max(110);
    let width = 900_u32.max(points.len() as u32 * label_width);
    let height = 520;
    let backend = SVGBackend::new(path, (width, height));
    let root = backend.into_drawing_area();
    root.fill(&WHITE)?;
    if points.is_empty() {
        root.draw(&Text::new(
            "No complete conditions",
            (width as i32 / 2, height as i32 / 2),
            ("sans-serif", 24).into_font().color(&BLACK),
        ))?;
        root.present()?;
        return Ok(());
    }
    let y_min = points
        .iter()
        .flat_map(|point| [point.lower, point.paper.unwrap_or(point.lower)])
        .fold(0.0_f64, f64::min)
        .min(-0.05);
    let y_max = points
        .iter()
        .flat_map(|point| [point.upper, point.paper.unwrap_or(point.upper)])
        .fold(1.0_f64, f64::max)
        .max(1.05)
        // Headroom so that the legend never covers a point.
        + 0.25;
    let mut chart = ChartBuilder::on(&root)
        .caption("Replication estimates and paper values", ("sans-serif", 24))
        .margin(25)
        .x_label_area_size(90)
        .y_label_area_size(55)
        .build_cartesian_2d(-0.5_f64..points.len() as f64 - 0.5, y_min..y_max)?;
    chart
        .configure_mesh()
        .disable_x_mesh()
        .x_labels(points.len())
        .x_label_formatter(&|value| {
            let index = value.round() as isize;
            usize::try_from(index)
                .ok()
                .and_then(|index| points.get(index))
                .map(|point| point.label.clone())
                .unwrap_or_default()
        })
        .y_desc("Rate or reward")
        .draw()?;
    chart.draw_series(points.iter().enumerate().map(|(index, point)| {
        let x = index as f64;
        PathElement::new(
            vec![(x, point.lower), (x, point.upper)],
            BLUE.stroke_width(2),
        )
    }))?;
    chart
        .draw_series(
            points.iter().enumerate().map(|(index, point)| {
                Circle::new((index as f64, point.estimate), 5, BLUE.filled())
            }),
        )?
        .label("Replication estimate and 95% CI")
        .legend(|(x, y)| {
            EmptyElement::at((x, y))
                + PathElement::new(vec![(-9, 0), (9, 0)], BLUE.stroke_width(2))
                + Circle::new((0, 0), 5, BLUE.filled())
        });
    let paper_points = points
        .iter()
        .enumerate()
        .filter_map(|(index, point)| point.paper.map(|paper| (index as f64, paper)))
        .collect::<Vec<_>>();
    if !paper_points.is_empty() {
        chart
            .draw_series(
                paper_points
                    .into_iter()
                    .map(|point| TriangleMarker::new(point, 7, RED.filled())),
            )?
            .label("Paper value")
            .legend(|(x, y)| TriangleMarker::new((x, y), 7, RED.filled()));
    }
    chart
        .configure_series_labels()
        .position(SeriesLabelPosition::UpperRight)
        .background_style(WHITE.mix(0.85))
        .border_style(BLACK)
        .draw()?;
    root.present()?;
    Ok(())
}
