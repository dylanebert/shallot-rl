export const series = [
    ["eval/episode_reward_per_step", "Evaluation reward per step"],
    ["training/total_loss", "Total loss"],
    ["training/policy_loss", "Policy loss"],
    ["training/v_loss", "Value loss"],
    ["training/entropy_loss", "Entropy loss"],
] as const;
export function curvePoints(text: string, key: string): [number, number][] {
    return text
        .split("\n")
        .slice(0, -1)
        .flatMap((line) => {
            if (!line.trim()) return [];
            const record = JSON.parse(line);
            return Number.isFinite(record.steps) && Number.isFinite(record[key])
                ? [[record.steps, record[key]]]
                : [];
        });
}
export function trainingPoints(
    metrics: string,
    evaluations: string,
    key: string,
): [number, number][] {
    const points = curvePoints(metrics, key);
    if (!key.startsWith("eval/")) return points;
    const initial = evaluations
        .split("\n")
        .slice(0, -1)
        .filter(Boolean)
        .map((line) => JSON.parse(line))
        .find((record) => record.steps === 0);
    return initial ? [[0, initial.rewardPerStep], ...points] : points;
}
export function plotSeries(metrics: string, evaluations: string) {
    const curves = series.map(([key, title]) => ({
        key,
        title,
        points: trainingPoints(metrics, evaluations, key),
    }));
    const end = Math.max(1, ...curves.flatMap((curve) => curve.points.map((point) => point[0])));
    return curves.map((curve) => {
        const logarithmic = curve.points.length > 0 && curve.points.every((point) => point[1] > 0);
        const transform = (value: number) => (logarithmic ? Math.log10(value) : value);
        const values = curve.points.map((point) => point[1]);
        const min = Math.min(...values),
            max = Math.max(...values);
        return {
            ...curve,
            end,
            min,
            max,
            scale: logarithmic ? "Logarithmic" : "Linear",
            coordinates: curve.points.map(([x, y]) => [
                72 + (x / end) * 240,
                88 -
                    ((transform(y) - transform(min)) / (transform(max) - transform(min) || 1)) * 64,
            ]),
        };
    });
}
export function drawCurves(metrics: string, evaluations: string, host: HTMLElement) {
    host.replaceChildren(
        ...plotSeries(metrics, evaluations).map(
            ({ key, title, points, min, max, end, scale, coordinates }) => {
                const section = document.createElement("div");
                const heading = document.createElement("h2");
                heading.textContent = key.startsWith("training/") ? `${title} (unitless)` : title;
                section.append(heading);
                if (!points.length) {
                    section.append("Waiting for measurements…");
                    return section;
                }

                const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
                svg.setAttribute("viewBox", "0 0 320 152");
                svg.dataset.scale = scale;
                svg.dataset.end = String(end);
                svg.setAttribute("role", "img");
                svg.setAttribute("aria-label", `${title} against environment steps`);
                const path = document.createElementNS(svg.namespaceURI, "polyline");
                path.setAttribute("points", coordinates.map(([x, y]) => `${x},${y}`).join(" "));
                svg.append(path);
                for (const [x, y] of coordinates) {
                    const dot = document.createElementNS(svg.namespaceURI, "circle");
                    dot.setAttribute("cx", String(x));
                    dot.setAttribute("cy", String(y));
                    dot.setAttribute("r", "2");
                    svg.append(dot);
                }
                for (const [x, y, label] of [
                    [72, 12, `${scale} value`],
                    [0, 32, max.toPrecision(3)],
                    [0, 88, min.toPrecision(3)],
                    [72, 108, "0"],
                    [240, 108, end.toLocaleString()],
                    [96, 132, "Environment steps"],
                ] as const) {
                    const text = document.createElementNS(svg.namespaceURI, "text");
                    text.setAttribute("x", String(x));
                    text.setAttribute("y", String(y));
                    text.textContent = label;
                    svg.append(text);
                }
                section.append(svg);
                return section;
            },
        ),
    );
}
