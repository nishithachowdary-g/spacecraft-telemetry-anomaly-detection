import { useEffect, useRef } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(ScrollTrigger);

/**
 * Applies GSAP ScrollTrigger choreography within a scoped container:
 * - `.spatial-card`: 3D perspective depth + subtle tilt/scale entrance
 * - `.stagger-group` / `.stagger-item`: staggered content reveals
 * - `.parallax-slow` / `.parallax-fast`: multi-layer depth parallax
 * - Honors `prefers-reduced-motion: reduce` via gsap.matchMedia()
 */
export function useScrollChoreography(deps: unknown[] = []) {
  const scopeRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const root = scopeRef.current;
    if (!root) return;

    const mm = gsap.matchMedia();

    mm.add("(prefers-reduced-motion: no-preference)", () => {
      const ctx = gsap.context(() => {
        // 1. Spatial 3D card entrances
        gsap.utils.toArray<HTMLElement>(".spatial-card", root).forEach((card, idx) => {
          gsap.fromTo(
            card,
            {
              opacity: 0,
              y: 36,
              rotateX: 8,
              scale: 0.97,
              transformPerspective: 1200,
            },
            {
              opacity: 1,
              y: 0,
              rotateX: 0,
              scale: 1,
              duration: 0.75,
              delay: Math.min(idx * 0.05, 0.25),
              ease: "power3.out",
              scrollTrigger: {
                trigger: card,
                start: "top 92%",
                once: true,
              },
            }
          );
        });

        // 2. Staggered list / table reveals
        gsap.utils.toArray<HTMLElement>(".stagger-group", root).forEach((group) => {
          const items = group.querySelectorAll(".stagger-item");
          if (items.length === 0) return;
          gsap.fromTo(
            items,
            { opacity: 0, y: 18 },
            {
              opacity: 1,
              y: 0,
              duration: 0.5,
              stagger: 0.06,
              ease: "power2.out",
              scrollTrigger: {
                trigger: group,
                start: "top 90%",
                once: true,
              },
            }
          );
        });

        // 3. Multi-layer parallax
        gsap.utils.toArray<HTMLElement>(".parallax-slow", root).forEach((el) => {
          gsap.to(el, {
            y: -28,
            ease: "none",
            scrollTrigger: {
              trigger: el,
              start: "top bottom",
              end: "bottom top",
              scrub: 0.6,
            },
          });
        });

        gsap.utils.toArray<HTMLElement>(".parallax-fast", root).forEach((el) => {
          gsap.to(el, {
            y: -55,
            ease: "none",
            scrollTrigger: {
              trigger: el,
              start: "top bottom",
              end: "bottom top",
              scrub: 0.4,
            },
          });
        });
      }, root);

      return () => ctx.revert();
    });

    return () => mm.revert();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return scopeRef;
}
