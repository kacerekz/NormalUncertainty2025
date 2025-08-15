using SpanCompression.Structures;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace SpanCompression
{
    public class ExpectedAdvantage(Span span) : IComparable<ExpectedAdvantage>
    {
        public Span Span { get; init; } = span;

        private Dictionary<int, double> before = [];        
        private Dictionary<int, double> after0 = [];        
        private Dictionary<int, double> after1 = [];

        public double ValueBefore { get; private set; }
        public double ValueAfter0 { get; private set; }
        public double ValueAfter1 { get; private set; }

        public int CompareTo(ExpectedAdvantage? other)
        {
            if (other == null)
                throw new InvalidOperationException();
            double a = Evaluate();
            double b = other.Evaluate();
            return a.CompareTo(b);
        }

        public void Update(ExpectedAdvantagePublisher cmp)
        {
            var values = cmp.Evaluate(Span.parent.ID, Span.axis);

            if (before.ContainsKey(cmp.ID))
            {
                ValueBefore -= before[cmp.ID];
                ValueAfter0 -= after0[cmp.ID];
                ValueAfter1 -= after1[cmp.ID];
            }

            before[cmp.ID] = values.Item1;
            after0[cmp.ID] = values.Item2;
            after1[cmp.ID] = values.Item3;

            ValueBefore += values.Item1;
            ValueAfter0 += values.Item2;
            ValueAfter1 += values.Item3;
        }
        
        public double Evaluate()
        {
            return ValueBefore - (ValueAfter0 + ValueAfter1) * 0.5f;
        }
    }

    public class ExpectedAdvantageComponent(int ID, Dictionary<int, Cell> cells, ISampler sampler) 
        : ExpectedAdvantagePublisher(ID)
    {
        public Dictionary<int, Cell> Cells { get; } = cells;
        public ISampler Sampler { get; init; } = sampler;

        public override (double, double, double) Evaluate(int id, Axis axis)
        {
            double before;
            double after0;
            double after1;

            Dictionary<int, Cell> cellsBefore = [];
            Dictionary<int, Cell> cellsAfter0 = [];
            Dictionary<int, Cell> cellsAfter1 = [];

            foreach (var cell in Cells)
            {
                cellsBefore.Add(cell.Key, cell.Value.Clone());
                cellsAfter0.Add(cell.Key, cell.Value.Clone());
                cellsAfter1.Add(cell.Key, cell.Value.Clone());
            }

            cellsAfter0[id].GetSpan(axis).Split(0);
            cellsAfter1[id].GetSpan(axis).Split(1);

            var samplesBefore = Sampler.Sample([.. cellsBefore.Values]).Values.ToArray();
            var samplesAfter0 = Sampler.Sample([.. cellsAfter0.Values]).Values.ToArray();
            var samplesAfter1 = Sampler.Sample([.. cellsAfter1.Values]).Values.ToArray();

            before = NormalUncertainty.GetTriangleNormalUncertainty(samplesBefore[0], samplesBefore[1], samplesBefore[2]);
            after0 = NormalUncertainty.GetTriangleNormalUncertainty(samplesAfter0[0], samplesAfter0[1], samplesAfter0[2]);
            after1 = NormalUncertainty.GetTriangleNormalUncertainty(samplesAfter1[0], samplesAfter1[1], samplesAfter1[2]);

            return (before, after0, after1);
        }
    }

    public abstract class ExpectedAdvantagePublisher(int ID)
    {
        public int ID { get; init; } = ID;  // ID of Face

        private List<ExpectedAdvantage> Observers { get; } = [];

        public void Update()
        {
            foreach (var observer in Observers)
                observer.Update(this);
        }

        public void RegisterObserver(ExpectedAdvantage observer)
        {
            Observers.Add(observer);
            observer.Update(this);
        }
        public abstract (double, double, double) Evaluate(int id, Axis axis);

    }
}
